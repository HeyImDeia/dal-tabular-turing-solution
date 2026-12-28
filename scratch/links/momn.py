"""Table 14: f03 is the adjusted sample skewness (four decimals) of n = f08 + 1 whole numbers. Probability of every value for n numbers by simulation (whole numbers from geometric-like and Poisson-like distributions, class weights by EM on the reference reals) against the smooth density of the same model.
f04 is a quartile of n whole numbers (one whole = 12 steps): for n = 4 k + 1 it is whole, for n = 4 k + 3 a multiple of a half, else of a quarter. Log ratio of its last digits given n against all n (shares of the reference reals).
usage: momn.py make -> scratch/links/mom/skew.npz ; momn.py check N ; momn.py OUTDIR N,N -> OUTDIR/z<N>_T14.npy"""
import sys,time,numpy as np,numba as nb,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from src.data import read_table
from src.split import split
from scratch.links.unit3 import codes
D=Path('scratch/links/mom');NM=40;OFF=70000;MU=[.6,1.,1.7,3.,5.,9.,16.,30.];Z3=22361
def dists():
    """cumulative distributions of the whole numbers: geometric-like (heavy) and Poisson-like (narrow) with the means MU"""
    x=np.arange(400.);o=[]
    from scipy.stats import nbinom,poisson
    for m in MU:o.append(nbinom.cdf(x,1,1/(1+m)))
    for m in MU:o.append(poisson.cdf(x,m))
    for m in MU:o.append(nbinom.cdf(x,3,3/(3+m)))
    return np.array(o)
@nb.njit(parallel=True)
def sim(F,NM,R,OFF,seeds):
    H=np.zeros((len(F),NM+1,2*OFF+1),np.float32)
    for q in nb.prange(len(F)*(NM-2)):
        f=q//(NM-2);n=q%(NM-2)+3;np.random.seed(seeds[q]);c=F[f];x=np.zeros(n)
        for r in range(R):
            s=0.
            for i in range(n):x[i]=np.searchsorted(c,np.random.random());s+=x[i]
            m=s/n;a=b=0.
            for i in range(n):d=x[i]-m;a+=d*d;b+=d*d*d
            if a<=1e-9:continue
            a/=n;b/=n;g=b/a**1.5*np.sqrt(n*(n-1.))/(n-2);k=int(np.floor(g*1e4+.5))
            if -OFF<=k<=OFF:H[f,n,k+OFF]+=1
    return H/R
def smoothrow(p,w=41):
    c=np.r_[0,np.cumsum(p,dtype=np.float64)];i=np.arange(len(p));a=np.maximum(i-w,0);b=np.minimum(i+w+1,len(p));return (c[b]-c[a])/(b-a)
def base(T='T14'):
    t=read_table(T);R=t.x[np.asarray(t.y)==0];z3=codes(T,'f03',R.f03.to_numpy(float)).min();z8=codes(T,'f08',R.f08.to_numpy(float)).min();return t,z3,z8
def raw(X,z3,z8,T='T14'):
    k=codes(T,'f03',X.f03.to_numpy(float))-z3-Z3;n=codes(T,'f08',X.f08.to_numpy(float))-z8+1;return k,n
class Model:
    def __init__(s):
        z=np.load(D/'skew.npz');H=z['H'];t,s.z3,s.z8=base();R=t.x.iloc[np.sort(np.asarray(split(t).ref))];k,n=raw(R,s.z3,s.z8);u=(n>=3)&(n<=NM)&(np.abs(k)<=OFF);P=H[:,n[u],k[u]+OFF].T.astype(float);sm=np.array([[smoothrow(H[f,m]) for m in range(3,NM+1)] for f in range(len(H))]);S=sm[:,n[u]-3,k[u]+OFF].T
        # weights of the classes depend on n only through the data; EM with a share e of rows that follow the smooth density
        w=np.ones(len(H))/len(H);e=.2
        for _ in range(400):
            a=P@w+1e-12;b=S@w+1e-12;r=e*b/(e*b+(1-e)*a);w=w*((((1-r)/a)[:,None]*P+(r/b)[:,None]*S).mean(0));w/=w.sum();e=float(np.clip(r.mean(),.005,.98))
        s.w,s.e=w,e;s.P=np.tensordot(w,H,1);s.S=np.zeros_like(s.P);s.S[3:]=np.tensordot(w,sm,1);s.pn=np.bincount(np.clip(n,0,400),minlength=401)+.3
        s.z4=codes('T14','f04',t.x[np.asarray(t.y)==0].f04.to_numpy(float)).min();c,q,b=s.quart(R,n);s.Q=np.full((3,4,4),0.)
        for i,j,l in zip(b,q,c):s.Q[i,j,l]+=1
        m0=s.Q.sum(1,keepdims=True);m0=(m0+1)/(m0+1).sum(2,keepdims=True);s.Q=(s.Q+4*m0)/(s.Q+4*m0).sum(2,keepdims=True);s.q0=m0
    def quart(s,X,n):
        r=(codes('T14','f04',X.f04.to_numpy(float))-s.z4)%12;return np.where(r==0,0,np.where(r==6,1,np.where((r==3)|(r==9),2,3))),n%4,np.digitize(n,[12,30])
    def feats(s,X):
        k,n=raw(X,s.z3,s.z8);ok=np.abs(k)<=OFF;i=np.where(ok,k,0)+OFF;u=(n>=3)&(n<=NM)&ok;l=np.zeros(len(k));m=np.where(u,n,3);l[u]=np.log((1-s.e)*s.P[m,i][u]+s.e*s.S[m,i][u]+1e-9)-np.log(s.S[m,i][u]+1e-9)
        # what the value alone says about n: posterior over all n with the frequencies of the counts
        ns=np.arange(3,NM+1);pr=s.pn[ns]/s.pn.sum();A=((1-s.e)*s.P[3:,:][:,i]+s.e*s.S[3:,:][:,i]).T*pr;B=s.S[3:,:][:,i].T*pr;lt=np.log(A.sum(1)+1e-10)-np.log(B.sum(1)+1e-10);q=A/np.maximum(A.sum(1,keepdims=True),1e-30);lt[~ok]=0
        mn=(q*np.log(ns)).sum(1);best=ns[q.argmax(1)];c4,q4,b4=s.quart(X,n);l4=np.log(s.Q[b4,q4,c4])-np.log(s.q0[b4,0,c4]);return np.column_stack([l,lt,l-lt,mn-np.log(np.clip(n,1,NM)),mn,q.max(1),(best==n).astype(float),np.where(u,q[np.arange(len(k)),m-3],0),l4,l+l4])
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    if sys.argv[1]=='make':
        t0=time.time();F=dists();H=sim(F,NM,3000000 if len(sys.argv)<3 else int(sys.argv[2]),OFF,np.random.default_rng(5).integers(1,2**31,len(F)*(NM-2)));np.savez_compressed(D/'skew.npz',H=H);print(H.shape,f'{time.time()-t0:.0f}s')
    elif sys.argv[1]=='check':
        N=int(sys.argv[2]);m=Model();print('share outside the rule',round(m.e,3),'weights',np.round(m.w,2).tolist());t,_,_=base();s=split(t);hold=t.x.iloc[np.sort(np.asarray(s.cal))];f0=m.feats(hold);from scratch.donorlink import rawrows;X=rawrows.rows('T14',N);g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/T14_{r}.npz',allow_pickle=True)['g'].astype(int) for r in range(4)]);import pandas as pd;f=np.concatenate([m.feats(x) for x in X])
        from sklearn.metrics import roc_auc_score as auc
        for j,nm in enumerate(('with n','any n','coupling','log n diff','log n','qmax','best','q of n','quartile','both')):print('%-10s'%nm,'hold-out mean %.2f'%f0[:,j].mean(),'| by g',' '.join('%.2f'%f[g==q,j].mean() for q in range(10)),'| AUC hold-out above g:',' '.join('%.3f'%auc(np.r_[np.ones(len(f0)),np.zeros((g==q).sum())],np.r_[f0[:,j],f[g==q,j]]) for q in range(1,10)))
    else:
        from scratch.donorlink import rawrows
        O=Path(sys.argv[1]);O.mkdir(exist_ok=True);m=Model()
        for N in sys.argv[2].split(','):
            f=O/f'z{N}_T14.npy'
            if not f.exists():np.save(f,np.concatenate([m.feats(x) for x in rawrows.rows('T14',int(N))]).astype('f2'))
        print('T14 inputs',sys.argv[2])
