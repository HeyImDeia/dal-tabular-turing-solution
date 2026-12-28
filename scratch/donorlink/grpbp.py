"""Shared-value evidence inside one table's test rows, three row types: R (real rows and generators with own values), C (G1, G2, G4: every value is copied from the hidden rows H), S (G6: with probability pi_j a value sits exactly on the hidden sample's minimum or maximum of the column).
For a value v with n visible matches: p = frequency (Gamma, discount s), h = copies in H (Poisson |H|p), b = v is the limit of H (lam, only if h>=1). f_R=p, f_C=h/|H|, f_S=pi*b+(1-pi)p. Every test row k contributes sum_c w_kc f_c(v|theta)/E f_c; messages leave out what the row itself said through this column. The C message is relative to what one row alone says; the S message is absolute (P(v|S)/P(v|R)), because the first-stage models do not assume that every extreme value may be the limit.
bp(X,V,part,LW,H,PL,PH,cw) -> E (rows x 2): log evidence of C and S against R, plus per-column messages."""
import numpy as np,numba as nb
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
def cnt_in(s,v):return np.searchsorted(s,v,'right')-np.searchsorted(s,v,'left')
def discount(a,q,Nv,Nq):
    nv=cnt_in(a,a)-1;kv=np.minimum(cnt_in(q,a),60);p=Nv/(Nv+Nq);m=nv<8;nbl=lambda k,r:gammaln(k+r)-gammaln(r)-gammaln(k+1)+r*np.log(p)+k*np.log1p(-p);return minimize_scalar(lambda z:-nbl(kv,nv+1-z)[m].sum(),bounds=(.001,.995),method='bounded').x
@nb.njit(cache=True)
def groups(gs,ge,mem,evo,gn,glam,gpi,col,s_,LW,M,Nv,H,Nt,lx,NHm,Msg):
    """gs,ge: member ranges of every value group; evo: member only evaluated (no partner). LW: log prior per row and type; M: current messages (rows, cols, 2)"""
    P=len(lx);w=np.empty((64,3));mu=np.empty((P,NHm,2));T=np.empty((P,NHm,2));phi=np.empty((64,P,NHm,2));lgh=np.zeros(NHm)
    for h in range(1,NHm):lgh[h]=lgh[h-1]+np.log(h)
    for G in range(len(gs)):
        a,b=gs[G],ge[G];K=b-a;j=col[G];s=s_[j];n=gn[G];lam=glam[G];pi=gpi[G];act=pi>0 and lam>0;B=2 if act else 1
        if K>64:continue
        sw=np.zeros(3)
        for q in range(K):
            i=mem[a+q];l0=LW[i,0];l1=LW[i,1];l2=LW[i,2]
            for c in range(M.shape[1]):
                if c!=j:l1+=M[i,c,0];l2+=M[i,c,1]
            l1=min(max(l1-l0,-14.),14.);l2=min(max(l2-l0,-14.),14.);z=1+np.exp(l1)+np.exp(l2);w[q,0]=1/z;w[q,1]=np.exp(l1)/z;w[q,2]=np.exp(l2)/z
            if evo[a+q]:continue
            for c in range(3):sw[c]+=w[q,c]
        NR,NC,NS=max(Nt[0]-sw[0],0.),max(Nt[1]-sw[1],0.),max(Nt[2]-sw[2],0.);top=-1e300
        for x in range(P):
            for h in range(NHm):
                v=(n-s)*lx[x]-Nv*np.exp(lx[x])-H*np.exp(lx[x])+h*(np.log(H)+lx[x])-lgh[h];mu[x,h,0]=v
                if v>top:top=v
        fR=fC=fS=0.
        for x in range(P):
            p=np.exp(lx[x])
            for h in range(NHm):
                y=np.exp(mu[x,h,0]-top)
                for bb in range(B):
                    pb=1. if B==1 else ((lam if bb else 1-lam) if h>=1 else (0. if bb else 1.));v=y*pb;mu[x,h,bb]=v;fR+=v*p;fC+=v*h/H;fS+=v*(pi*bb+(1-pi)*p)
        if not act:fS=fR
        best=-1e300
        for x in range(P):
            p=np.exp(lx[x])
            for h in range(NHm):
                f1=h/H/fC
                for bb in range(B):
                    v=mu[x,h,bb]
                    if v<=0:T[x,h,bb]=-1e300;continue
                    f2=(pi*bb+(1-pi)*p) if act else p;l=np.log(v)-NR*p-NC*h/H-NS*f2;f2/=fS;g=p/fR
                    for q in range(K):
                        if not evo[a+q]:o=w[q,0]*g+w[q,1]*f1+w[q,2]*f2;phi[q,x,h,bb]=o;l+=np.log(o)
                    T[x,h,bb]=l
                    if l>best:best=l
        for q in range(K):
            m0=m1=m2=0.;ev=evo[a+q]
            for x in range(P):
                p=np.exp(lx[x]);g=p/fR
                for h in range(NHm):
                    f1=h/H/fC
                    for bb in range(B):
                        if T[x,h,bb]<best-80:continue
                        v=np.exp(T[x,h,bb]-best)
                        if not ev:v/=phi[q,x,h,bb]
                        m0+=v*g;m1+=v*f1;m2+=v*((pi*bb+(1-pi)*p)/fS if act else g)
            i=mem[a+q];Msg[i,j,0]=np.log(m1+1e-300)-np.log(m0+1e-300);Msg[i,j,1]=np.log(m2*fS+1e-300)-np.log(m0*fR+1e-300) if act else 0.
def bp(X,V,part,LW,H,PL,PH,cw=None,iters=4,damp=.7,nmax=8,vis_self=None,NHm=21,P=40,hard=None):
    """part: rows acting as partners; other rows are only evaluated (vis_self: they are counted in V themselves). LW (N,3) log prior weights. cw: column weights (dependent columns)"""
    N,d=X.shape;vis_self=np.zeros(N,bool) if vis_self is None else vis_self;Nv=len(V);cw=np.ones(d) if cw is None else cw;w0=np.exp(LW-np.logaddexp.reduce(LW,1,keepdims=True));Nt=w0[part].sum(0);s_=np.zeros(d);gs,ge,mem,evo,gn,gl,gp,col=[],[],[],[],[],[],[],[];pos=0;rho=Nv/(Nv+H)
    for j in range(d):
        v=X[:,j];a=np.sort(V[:,j]);q=np.sort(v[part&(w0[:,0]>.7)]);s_[j]=discount(a,q,Nv,max(len(q),1));n=cnt_in(a,v)-vis_self;lt=np.searchsorted(a,v,'left');gt=Nv-np.searchsorted(a,v,'right');ok=np.flatnonzero(n<nmax);o=ok[np.lexsort((vis_self[ok],v[ok]))]
        if not len(o):continue
        vv=v[o];nn=n[o];br=np.r_[True,(vv[1:]!=vv[:-1])|(nn[1:]!=nn[:-1])];st=np.flatnonzero(br);en=np.r_[st[1:],len(o)]
        # rows counted in V form their own group with the same partners
        for b0,b1 in zip(st,en):
            i0=o[b0];me=o[b0:b1];pr=me[part[me]];ev=me[~part[me]]
            if vis_self[i0]:lo_,hi_=np.searchsorted(vv,vv[b0],'left'),np.searchsorted(vv,vv[b0],'right');al=o[lo_:hi_];pr=al[part[al]];ev=me[~part[me]]
            if len(pr)+len(ev)>64:pr=pr[:64-min(len(ev),8)];ev=ev[:8]
            m_=np.r_[pr,ev];gs.append(pos);pos+=len(m_);ge.append(pos);mem.append(m_);evo.append(np.r_[np.zeros(len(pr),bool),np.ones(len(ev),bool)]);gn.append(n[i0]);L=rho**(lt[i0]+.5);U=rho**(gt[i0]+.5);lo=L*PL[j]>=U*PH[j];gl.append(L if lo else U);gp.append(PL[j] if lo else PH[j]);col.append(j)
    M=np.zeros((N,d,2))
    if not gs:return M.sum(1),M
    gs,ge,mem,evo,gn,gl,gp,col=np.array(gs),np.array(ge),np.concatenate(mem),np.concatenate(evo),np.array(gn,float),np.array(gl),np.array(gp),np.array(col);gp=np.where((gp*Nt[2]<.3)|(gl<.02),0.,gp);lx=np.linspace(np.log(3e-4/Nv),np.log((nmax+14)/Nv),P);LWs=LW-LW[:,:1]
    for it in range(iters):
        Z=np.zeros_like(M);groups(gs,ge,mem,evo,gn,gl,gp,col,s_,LWs,M,float(Nv),float(H),Nt,lx,NHm,Z);Z*=cw[None,:,None];M=damp*Z+(1-damp)*M if it else Z
    return M.sum(1),M
def colweights(V,k=1.,cap=3000):
    """1/(1+expected number of other columns that repeat together with a rare repeat of this column among the visible reals)"""
    d=V.shape[1];w=np.ones(d);base=np.array([((np.unique(V[:,b],return_counts=True)[1]/len(V))**2).sum() for b in range(d)])
    for a in range(d):
        u,inv,c=np.unique(V[:,a],return_inverse=True,return_counts=True);ok=np.flatnonzero((c>=2)&(c<=6))[:cap];P=[]
        for g in ok:
            r=np.flatnonzero(inv==g);P+=[(r[i],r[q]) for i in range(len(r)) for q in range(i)]
        if len(P)<10:continue
        P=np.array(P);D=(V[P[:,0]]==V[P[:,1]]).mean(0)-base;D[a]=0;w[a]=1/(1+np.clip(D,0,1)[D>.05].sum())
    return w**k
def satur(T,num,G6V='g6v2'):
    """share of a G6 copy's rows on its own lowest/highest value (repeated values only), averaged over copies"""
    import pandas as pd
    x=pd.read_parquet(f'scratch/donorlink/sim/{G6V}/{T}.parquet');k=x['__k'].to_numpy();X=x[num].to_numpy(float);lo,hi=[],[]
    for q in np.unique(k):
        A=X[k==q];a,b=(A==A.min(0)).sum(0),(A==A.max(0)).sum(0);lo.append(np.where(a>=2,a,0)/len(A));hi.append(np.where(b>=2,b,0)/len(A))
    return np.mean(lo,0),np.mean(hi,0)
