"""Rows per generator in the test under the count rule (Dec 25): S synthetic test rows, k generators present; every one of them has 30 rows (floor), 1.6 S / k rows (limit) or something in between, and the counts add up to S. Two kinds of evidence, both for the ACTUAL counts of this test set:
 (1) moments of the simulated scores (cap1.py: x, V per table), error bars times INF;
 (2) row likelihoods of a finished final: log P(rows | exactly c_g rows of every generator) by a saddle point (tilts theta with expected counts c, minus the log number of arrangements), to the power TE, because the likelihood ratios are not perfect.
Both come from the same rows, so their logs are averaged (weights WM and 1-WM), not added. Sets of present generators, floor / limit / between are enumerated; rest: prior of the states; k = min(7, S // 30) except in very few tables (share learned).
usage: capc.py FINAL MOMENTS.npz NEWNAME|- [COMPARISON] ; env INF 1.5 TE .5 WM .5 TOP 400 IT 3 PJ 4 RHO 0 (> 0: prior of the counts from shares drawn independently with log-uniform tails of density RHO and then cut at floor and limit with one common factor: every generator between the limits beyond the first one costs a factor RHO) -> scratch/donorlink/post10_<NEWNAME>.npz"""
import sys,os,math,time,numpy as np,numba as nb
from itertools import combinations
from scipy.special import gammaln
from src.data import TABLES
from scratch.donorlink.cbase import index,y
E=lambda k,v:type(v)(os.environ.get(k,v));INF,TE,WM,TOP,IT,PJ=E('INF',1.5),E('TE',.5),E('WM',.5),E('TOP',400),E('IT',3),E('PJ',4);RHO=E('RHO',0.);TL=list(TABLES);EX={k:float(v) for k,v in np.load('scratch/links/exact.npz').items()}
@nb.njit(cache=True,fastmath=True,nogil=True)
def solve(r,c,eta,it):
    """r rows x m (column 0 = real, scaled so that the largest entry of a row is 1), c = m counts > 0 ; returns log P(rows | c), eta (log tilts, eta[0] = 0), posterior covariance of the class sums (without column 0)"""
    n,m=r.shape;p=np.zeros(m);H=np.zeros((m-1,m-1));g=np.zeros(m-1);l=0.
    for k in range(it+1):
        H[:]=0;g[:]=0;l=0.;t=np.exp(eta)
        for i in range(n):
            s=0.
            for j in range(m):p[j]=t[j]*r[i,j];s+=p[j]
            l+=math.log(s)
            for j in range(1,m):
                a=p[j]/s;g[j-1]+=a;H[j-1,j-1]+=a
                for h in range(1,j+1):H[j-1,h-1]-=a*p[h]/s
        for j in range(m-1):
            g[j]-=c[j+1]
            for h in range(j):H[h,j]=H[j,h]
        if k==it or np.abs(g).max()<.02:break
        st=np.linalg.solve(H+np.eye(m-1)*.02,g);b=np.abs(st).max();eta=eta.copy();eta[1:]-=st*min(1.,2./max(b,1e-12))
    return l,eta,H
def lnp(r,c,eta,it=12):
    l,eta,H=solve(r,c,eta,it);sg,ld=np.linalg.slogdet(np.eye(len(c)-1)+2*math.pi*H);return l-(c*eta).sum()-.5*ld-(gammaln(c.sum()+1)-gammaln(c+1).sum()),eta,H
@nb.njit(cache=True,nogil=True)
def enum(x,J,P,S,cap,lf,lc,lm,CV,W,rho):
    """states floor / limit / between of one set P with total S: quadratic evidence at the best counts, CV counts, W log weights"""
    k=len(P);n3=3**k;ld=math.log(math.log(cap/30.));s=np.zeros(k,np.int64);A=np.zeros((9,9));b=np.zeros(9);M=np.zeros(9,np.int64)
    for q in range(n3):
        t=q;m=0;fix=0.;lp=0.;c=np.zeros(9)
        for a in range(k):
            s[a]=t%3;t//=3
            if s[a]==0:c[P[a]]=30.;fix+=30.;lp+=lf
            elif s[a]==1:c[P[a]]=cap;fix+=cap;lp+=lc
            else:M[m]=P[a];m+=1;lp+=lm-ld
        W[q]=-1e300;R=S-fix
        if m==0 or R<30.*m or R>cap*m:continue
        for i in range(m):
            b[i]=0.
            for g in range(9):b[i]+=J[M[i],g]*(x[g]-c[g])
            for j in range(m):A[i,j]=J[M[i],M[j]]
        Ai=np.linalg.inv(A[:m,:m].copy());u=np.zeros(m);v=np.zeros(m)
        for i in range(m):
            for j in range(m):u[i]+=Ai[i,j]*b[j];v[i]+=Ai[i,j]
        sv=v.sum();lam=(u.sum()-R)/sv;z=u-lam*v
        # best counts outside the limits: the state with this generator at the floor or at the limit covers it
        bad=False
        for i in range(m):
            if z[i]<29.5 or z[i]>cap+.5:bad=True
        if bad:continue
        nF=0;nC=0
        for a in range(k):nF+=s[a]==0;nC+=s[a]==1
        if rho>0:
            lp=(m-1)*math.log(rho)+math.log(R)+math.lgamma(nF+1.)+math.lgamma(nC+1.)-math.lgamma(nF+nC+2.)
        for i in range(m):c[M[i]]=z[i];lp-=math.log(z[i])
        if m>1:lp+=min(.5*(m-1)*math.log(2*math.pi)-.5*math.log(max(np.linalg.det(A[:m,:m].copy()),1e-300))-.5*math.log(sv),(m-1)*math.log(max(cap-30.,1.)))
        e=0.
        for i in range(9):
            for j in range(9):e+=(c[i]-x[i])*J[i,j]*(c[j]-x[j])
        W[q]=lp;CV[q,:9]=c;CV[q,9]=-.5*e
def lnorm(S,k,cap,lf,lc,lm,rho,box={}):
    """log of the total prior weight of all states with the sum S (whole numbers between floor and limit), so that every S and k starts with the same weight"""
    key=(round(S),k,round(cap,2),round(lf,3),round(lc,3),round(lm,3),rho)
    if key in box:return box[key]
    lo,hi=30,int(cap);h=np.zeros(hi+1);h[lo:]=1/np.arange(lo,hi+1);hm=[None,h];z=0.;ld=math.log(math.log(cap/30.)) if cap>30.5 else -4.
    for m in range(2,k+1):hm.append(np.convolve(hm[-1],h))
    for m in range(1,k+1):
        for f in range(0,k-m+1):
            c=k-m-f;R=S-30.*f-cap*c;r=int(round(R))
            if r<30*m or r>=len(hm[m]):continue
            w=math.comb(k,m)*math.comb(k-m,f)*hm[m][r];z+=w*(rho**(m-1)*R*math.exp(math.lgamma(f+1)+math.lgamma(c+1)-math.lgamma(f+c+2)) if rho>0 else math.exp(lf*f+lc*c+(lm-ld)*m))
    box[key]=math.log(max(z,1e-300));return box[key]
class Tab:
    def __init__(s,T,Z,M):
        s.T=T;ix=index[TL.index(T)];te=ix[y[ix]<0];L=Z['L'][te].astype(float).copy();L[:,1:]-=Z['F'][te];s.n=len(te);s.r=np.exp(np.maximum(L-L.max(1,keepdims=True),-30));s.x=M['x_'+T].astype(float);V=M['V_'+T]*INF**2+np.eye(9)*.5;s.V=V;s.J=np.linalg.inv(V);s.sd=np.sqrt(np.diag(V));s.mem={}
    def cands(s,par):
        """best TOP candidates by prior and widened moment evidence"""
        lf,lc,lm,lk=par;x,sd,n=s.x,s.sd,s.n;J=s.J/3;w=3**.5*sd;sure=[g for g in range(9) if x[g]-15>4.5*w[g]];no=[g for g in range(9) if x[g]+4.5*w[g]<20];fr=[g for g in range(9) if g not in sure and g not in no];o=np.ones(9)
        if s.T in EX:SG=[n-EX[s.T]]
        else:e_=np.sqrt(3*o@s.V@o);lo,hi=max(.15*n,x.sum()-4*e_),min(.30*n,x.sum()+4*e_);SG=np.unique(np.linspace(math.ceil(lo),math.floor(hi),min(41,int(hi-lo)+1)).round())
        O=[]
        for S in SG:
            for k in range(max(3,len(sure)),8):
                cap=1.6*S/k
                if k*30>S or cap<30:continue
                for a in combinations(fr,k-len(sure)):
                    P=np.array(sorted(sure+list(a)));CV=np.zeros((3**k,10));W=np.zeros(3**k);enum(x,J,P,float(S),float(cap),lf,lc,lm,CV,W,RHO);W+=lk[min(7,int(S+.5)//30)-k]-math.log(math.comb(9,k))-math.log(len(SG))-lnorm(S,k,cap,lf,lc,lm,RHO);q=np.flatnonzero(W+CV[:,9]>-1e200);O.append(np.c_[W[q],CV[q],np.full(len(q),S),np.full(len(q),k)])
        O=np.concatenate(O);v=O[:,0]+O[:,10];o=np.argsort(-v)[:TOP];return O[o]
    def run(s,par):
        O=s.cands(par);lp=O[:,0];c=O[:,1:10];d=c-s.x;m=-.5*np.einsum('ij,jk,ik->i',d,s.J,d);l=np.zeros(len(O))
        for i,ci in enumerate(c):
            key=tuple(ci.round(1))
            if key not in s.mem:
                P=np.flatnonzero(ci>0);cc=np.r_[s.n-ci.sum(),ci[P]];s.mem[key]=lnp(s.r[:,np.r_[0,P+1]],cc,np.log(cc/cc[0]))[0]
            l[i]=s.mem[key]
        v=lp+WM*m+(1-WM)*TE*l;mx=v.max();w=np.exp(v-mx);w/=w.sum();cap=1.6*O[:,11]/O[:,12];st=np.stack([((c>0)&(c<=30.01)).sum(1),(c>=cap[:,None]-.01).sum(1)],1);st=np.c_[st,(c>0).sum(1)-st.sum(1)];return dict(C=w@c,Q=w@(c>0),se=w@st,kd=np.bincount((np.minimum(7,(O[:,11]+.5)//30)-O[:,12]).astype(int),w,10),kk=w@O[:,12],ev=mx+math.log(np.exp(v-mx).sum()),S=w@O[:,11],cap=w@cap,neff=1/(w**2).sum(),top=[(w[j],O[j,11],O[j,12],c[j]) for j in np.argsort(-w)[:3]],lb=l.max())
if __name__=='__main__':
    from joblib import Parallel,delayed
    F,MO,NEW=sys.argv[1:4];CMP=sys.argv[4] if len(sys.argv)>4 else None;TB=sys.argv[5].split(',') if len(sys.argv)>5 else list(TABLES);f=f'scratch/donorlink/post10_{NEW}.npz';assert NEW=='-' or not os.path.exists(f),f;t0=time.time();p=np.array([.5,.22,.28]);pk=np.zeros(10);pk[:5]=[.94,.03,.01,.01,.01];Zp=f'scratch/donorlink/final_{F}.npz'
    Z=np.load(Zp);Z={k:Z[k] for k in('L','F')};M=np.load(MO);M={k:M[k] for k in M.files};H={T:Tab(T,Z,M) for T in TB}
    with Parallel(n_jobs=PJ,backend='threading') as pool:
        for it in range(IT):
            par=(*np.log(p),np.log(pk+1e-12));R=dict(zip(TB,pool(delayed(H[T].run)(par) for T in TB)));se=sum(r['se'] for r in R.values());kd=sum(r['kd'] for r in R.values());print(f'round {it}: floor {p[0]:.3f} limit {p[1]:.3f} between {p[2]:.3f} | missing to min(7, S/30): 0 1 2 ..',pk[:5].round(3),f'| log evidence {sum(r["ev"] for r in R.values()):.1f} {time.time()-t0:.0f}s',flush=True);p=(se+.5)/(se+.5).sum();pk[:5]=(kd[:5]+[.5,.2,.1,.1,.1])/(kd[:5].sum()+1)
    C=np.zeros((38,10));Q=np.zeros((38,9));K=np.load(f'scratch/donorlink/post10_{CMP}.npz') if CMP else None
    for T in TB:
        i=TL.index(T);r=R[T];C[i,1:]=r['C'];C[i,0]=H[T].n-r['C'].sum();Q[i]=r['Q'];print(f"{T} S {r['S']:.0f}{'*' if T in EX else ' '} k {r['kk']:.2f} limit {r['cap']:.1f} neff {r['neff']:.1f} |",' '.join(f"G{g+1} {r['C'][g]:.0f}({r['Q'][g]:.2f})"+(f"<{K['C'][i,g+1]:.0f}({K['Q'][i][-9:][g]:.2f})" if K is not None else '') for g in range(9) if r['Q'][g]>.03 or (K is not None and K['Q'][i][-9:][g]>.03)),'| best',f"{r['top'][0][0]:.2f}",' '.join(f'{v:.0f}' for v in r['top'][0][3]),flush=True)
    print('present cells',Q.sum().round(1),'uncertain',int(((Q>.1)&(Q<.9)).sum()))
    if os.environ.get('SHOW'):
        for T in TB:
            O=H[T].cands(par);c=O[:,1:10];d=c-H[T].x;m=-.5*np.einsum('ij,jk,ik->i',d,H[T].J,d);l=np.array([H[T].mem.get(tuple(v.round(1)),np.nan) for v in c]);v=O[:,0]+WM*m+(1-WM)*TE*l;print(T,'moments',H[T].x.round(0),'sd',H[T].sd.round(0))
            seen=set()
            for j in np.argsort(-v):
                k=tuple(np.flatnonzero(c[j]>0)+1)
                if k in seen:continue
                seen.add(k);print(f'   {v[j]-np.nanmax(v):7.2f} prior {O[j,0]-O[np.nanargmax(v),0]:6.2f} moments {m[j]-m[np.nanargmax(v)]:6.2f} likelihood {l[j]-l[np.nanargmax(v)]:6.2f} | S {O[j,11]:.0f}',' '.join(f'{a:.0f}' for a in c[j]))
                if len(seen)>7:break
    if NEW!='-':assert len(TB)==38;np.savez(f,C=C,Q=Q)
