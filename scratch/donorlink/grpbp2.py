"""Shared-value evidence inside one table's test rows, four row types: R (real rows and generators with own values), C (G1, G2, G4: every value is copied from the hidden rows H), S (G6: with probability pi_j a value sits exactly on the hidden sample's minimum or maximum), L (G7, G8: with probability qi_j a value sits exactly on the minimum or maximum of the whole real table, to which the generators' output is clipped).
For a value v with n visible matches: p = frequency (Gamma, discount s), h = copies in H (Poisson |H|p), b = v is the limit of H (lam, only if h>=1), e = v is the limit of the whole table (possible only if no seen value lies beyond v). f_R=p, f_C=h/|H|, f_S=pi*b+(1-pi)p, f_L=qi*e+(1-qi)p. Every test row k contributes sum_c w_kc f_c(v|theta)/E f_c; messages leave out what the row itself said through this column. Rows that are visible reals themselves (vis_self) get their message from an own group, because one match less counts for them; the test rows with the same value take part in it, but keep the message of their own group (until December 26 they got the one of the second group, with one match too few). The C message is relative to what one row alone says; the S message is absolute, P(v|S)/P(v|R); the L message is returned in both forms.
bp(X,V,part,LW,H,PL,PH,QL,QH,cw) -> E (rows x 4): log evidence of C, S, L (absolute), L (relative) against R."""
import numpy as np,numba as nb
from scratch.donorlink.grpbp import cnt_in,discount,colweights,satur
@nb.njit(cache=True)
def groups(gs,ge,mem,evo,brw,gn,glam,gpi,gext,gqi,col,s_,LW,M,Nv,H,Nt,lx,NHm,Msg,BR):
    P=len(lx);w=np.empty((64,4));mu=np.empty((P,NHm,4));T=np.empty((P,NHm,4));phi=np.empty((64,P,NHm,4));lgh=np.zeros(NHm);f=np.empty(4)
    for h in range(1,NHm):lgh[h]=lgh[h-1]+np.log(h)
    for G in range(len(gs)):
        a,b=gs[G],ge[G];K=b-a;j=col[G];s=s_[j];n=gn[G];lam=glam[G];pi=gpi[G];ext=gext[G];qi=gqi[G] if ext>0 else 0.;act=pi>0 and lam>0;acl=qi>0
        if K>64:continue
        sw=np.zeros(4)
        for q in range(K):
            i=mem[a+q];z=1.;l=np.zeros(4)
            for c in range(1,4):
                v=LW[i,c]-LW[i,0]
                for cc in range(M.shape[1]):
                    if cc!=j:v+=M[i,cc,c-1]
                l[c]=min(max(v,-14.),14.);z+=np.exp(l[c])
            for c in range(4):w[q,c]=np.exp(l[c])/z
            if evo[a+q]:continue
            for c in range(4):sw[c]+=w[q,c]
        N0,N1,N2,N3=max(Nt[0]-sw[0],0.),max(Nt[1]-sw[1],0.),max(Nt[2]-sw[2],0.),max(Nt[3]-sw[3],0.);top=-1e300
        for x in range(P):
            for h in range(NHm):
                v=(n-s)*lx[x]-Nv*np.exp(lx[x])-H*np.exp(lx[x])+h*(np.log(H)+lx[x])-lgh[h];mu[x,h,0]=v
                if v>top:top=v
        fR=fC=fS=fL=0.
        for x in range(P):
            p=np.exp(lx[x])
            for h in range(NHm):
                y=np.exp(mu[x,h,0]-top)
                for bb in range(4):
                    b6=bb&1;b7=bb>>1
                    p6=((lam if b6 else 1-lam) if h>=1 else (0. if b6 else 1.)) if act else (0. if b6 else 1.);p7=(ext if b7 else 1-ext) if acl else (0. if b7 else 1.);v=y*p6*p7;mu[x,h,bb]=v;fR+=v*p;fC+=v*h/H;fS+=v*(pi*b6+(1-pi)*p);fL+=v*(qi*b7+(1-qi)*p)
        if not act:fS=fR
        if not acl:fL=fR
        best=-1e300
        for x in range(P):
            p=np.exp(lx[x])
            for h in range(NHm):
                for bb in range(4):
                    v=mu[x,h,bb]
                    if v<=0:T[x,h,bb]=-1e300;continue
                    b6=bb&1;b7=bb>>1;f2=(pi*b6+(1-pi)*p) if act else p;f3=(qi*b7+(1-qi)*p) if acl else p;l_=np.log(v)-N0*p-N1*h/H-N2*f2-N3*f3;g0=p/fR;g1=h/H/fC;g2=f2/fS;g3=f3/fL
                    for q in range(K):
                        if not evo[a+q]:o=w[q,0]*g0+w[q,1]*g1+w[q,2]*g2+w[q,3]*g3;phi[q,x,h,bb]=o;l_+=np.log(o)
                    T[x,h,bb]=l_
                    if l_>best:best=l_
        BR[G]=0.
        if act:
            u0=u1=0.
            for x in range(P):
                for h in range(NHm):
                    for bb in range(4):
                        if T[x,h,bb]<best-80:continue
                        if bb&1:u1+=np.exp(T[x,h,bb]-best)
                        else:u0+=np.exp(T[x,h,bb]-best)
            BR[G]=u1/max(u0,1e-30)
        for q in range(K):
            if brw[a+q]:continue
            m0=m1=m2=m3=0.;ev=evo[a+q]
            for x in range(P):
                p=np.exp(lx[x])
                for h in range(NHm):
                    for bb in range(4):
                        if T[x,h,bb]<best-80:continue
                        v=np.exp(T[x,h,bb]-best);b6=bb&1;b7=bb>>1
                        if not ev:v/=phi[q,x,h,bb]
                        m0+=v*p/fR;m1+=v*h/H/fC;m2+=v*((pi*b6+(1-pi)*p)/fS if act else p/fR);m3+=v*((qi*b7+(1-qi)*p)/fL if acl else p/fR)
            i=mem[a+q];l0=np.log(m0+1e-300);Msg[i,j,0]=np.log(m1+1e-300)-l0;Msg[i,j,1]=np.log(m2*fS+1e-300)-np.log(m0*fR+1e-300) if act else 0.;Msg[i,j,2]=np.log(m3*fL+1e-300)-np.log(m0*fR+1e-300) if acl else 0.;Msg[i,j,3]=np.log(m3+1e-300)-l0 if acl else 0.
def bp(X,V,part,LW,H,PL,PH,QL,QH,cw=None,iters=4,damp=.7,nmax=8,vis_self=None,NHm=21,P=40,ext=.7):
    """part: rows acting as partners; other rows are only evaluated (vis_self: they are counted in V themselves). LW (N,4) log prior weights R, C, S, L. ext: prior probability that the most extreme value seen is the limit of the whole table"""
    N,d=X.shape;vis_self=np.zeros(N,bool) if vis_self is None else vis_self;Nv=len(V);cw=np.ones(d) if cw is None else cw;w0=np.exp(LW-np.logaddexp.reduce(LW,1,keepdims=True));Nt=w0[part].sum(0);s_=np.zeros(d);gs,ge,mem,evo,gn,gl,gp,gx,gq,col,gsd,brw,sib=[],[],[],[],[],[],[],[],[],[],[],[],[];pos=0;rho=Nv/(Nv+H)
    for j in range(d):
        v=X[:,j];a=np.sort(V[:,j]);q=np.sort(v[part&(w0[:,0]>.7)]);s_[j]=discount(a,q,Nv,max(len(q),1));n=cnt_in(a,v)-vis_self;lt=np.searchsorted(a,v,'left');gt=Nv-np.searchsorted(a,v,'right');mn=min(a[0],v[part].min() if part.any() else a[0]);mx=max(a[-1],v[part].max() if part.any() else a[-1]);ok=np.flatnonzero(n<nmax);o=ok[np.lexsort((vis_self[ok],v[ok]))]
        if not len(o):continue
        vv=v[o];nn=n[o];br=np.r_[True,(vv[1:]!=vv[:-1])|(nn[1:]!=nn[:-1])];st=np.flatnonzero(br);en=np.r_[st[1:],len(o)]
        for b0,b1 in zip(st,en):
            i0=o[b0];me=o[b0:b1];pr=me[part[me]];ev=me[~part[me]];bo=bool(vis_self[i0])
            if vis_self[i0]:lo_,hi_=np.searchsorted(vv,vv[b0],'left'),np.searchsorted(vv,vv[b0],'right');al=o[lo_:hi_];pr=al[part[al]];ev=me[~part[me]]
            if len(pr)+len(ev)>64:pr=pr[:64-min(len(ev),8)];ev=ev[:8]
            m_=np.r_[pr,ev];brw.append(np.r_[np.full(len(pr),bo),np.zeros(len(ev),bool)]);sib.append(len(gs)-1 if bo and b0>0 and vv[b0-1]==vv[b0] else -1);gs.append(pos);pos+=len(m_);ge.append(pos);mem.append(m_);evo.append(np.r_[np.zeros(len(pr),bool),np.ones(len(ev),bool)]);gn.append(n[i0]);L=rho**(lt[i0]+.5);U=rho**(gt[i0]+.5);lo=L*PL[j]>=U*PH[j];gl.append(L if lo else U);gp.append(PL[j] if lo else PH[j]);x0=vv[b0];gsd.append(2*j+(0 if lo else 1));gx.append(ext if (x0<=mn or x0>=mx) else 0.);gq.append(QL[j] if x0<=mn else (QH[j] if x0>=mx else 0.));col.append(j)
    M=np.zeros((N,d,4))
    if not gs:return M.sum(1),M
    gs,ge,mem,evo,gn,gl,gp,gx,gq,col=np.array(gs),np.array(ge),np.concatenate(mem),np.concatenate(evo),np.array(gn,float),np.array(gl),np.array(gp),np.array(gx),np.array(gq),np.array(col);gp=np.where((gp*Nt[2]<.3)|(gl<.02),0.,gp);gq=np.where(gq*Nt[3]<.05,0.,gq);lx=np.linspace(np.log(3e-4/Nv),np.log((nmax+14)/Nv),P);LWs=LW-LW[:,:1]
    # only one value per column side can be the hidden sample's limit: the odds of the other values of that side lower a value's prior
    gsd=np.array(gsd);brw=np.concatenate(brw);sib=np.array(sib);own=np.array([not (evo|brw)[a:b_].all() for a,b_ in zip(gs,ge)]);l0=np.clip(gl,0,1-1e-6);odd=l0/(1-l0);BR=np.zeros(len(gs))
    for it in range(iters):
        if it:r=np.where(own,np.minimum(BR,1e12),0.);S=np.bincount(gsd,r,minlength=2*d);r=np.where(sib>=0,r[sib],r);o_=odd/(1+np.maximum(S[gsd]-r,0));gl=o_/(1+o_);BR0=BR
        Z=np.zeros_like(M);groups(gs,ge,mem,evo,brw,gn,gl,gp,gx,gq,col,s_,LWs,M,float(Nv),float(H),Nt,lx,NHm,Z,BR);Z*=cw[None,:,None];M=damp*Z+(1-damp)*M if it else Z
    return M.sum(1),M
def clipshare(T,num,w7,w8):
    """share of a simulated G7 / G8 copy's rows on the limits of the reference it was clipped to; mixed with the table's expected numbers of G7 and G8 rows"""
    import pandas as pd
    from src.data import read_table
    from src.split import split
    from scratch.donorlink.pools import frame
    t=read_table(T);ref=t.x.iloc[np.sort(split(t).ref)].reset_index(drop=True);R=np.round(ref[num].to_numpy(float),6);lo,hi=R.min(0),R.max(0);o=[]
    for g in(7,8):X=np.round(frame(T,g,list(t.x.columns),ref,num)[num].to_numpy(float),6);o.append(((X==lo).mean(0),(X==hi).mean(0)))
    s=max(w7+w8,1e-9);return tuple((w7*o[0][q]+w8*o[1][q])/s for q in(0,1))
