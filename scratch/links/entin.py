"""Tables 31 and 21: one column is the Shannon entropy (natural log; T31 three decimals, T21 four) of the counts of n members in s classes, n and s are two other columns. lawx.py checks this exactly for groups of up to 26 members only. Here: all groups whose surplus d = n - s is at most MX (every partition of d is listed), with a probability for every printed value.
Probability of the counts given n and s: Gibbs partition with one parameter sigma (weights prod Gamma(a - sigma) / Gamma(1 - sigma) / a! / prod m_i!), sigma from the reference reals.
Inputs: log ratio of the printed value against the same probabilities smoothed over its neighbourhood (0 without a statement), rule broken / no statement / kept, how sharp the test is (share of the neighbouring values that are possible at all), distance to the nearest possible value, standard score of the entropy given n and s (all sizes), log of the smoothed probability, surplus.
usage: entin.py check T N ; entin.py OUTDIR T,T N,N"""
import sys;import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from numba import njit
from scipy.special import gammaln
from src.data import read_table
from src.split import split
from scratch.links.unit3 import codes
#      members   classes   entropy: steps + offset = printed value in units, units per nat, half width of the neighbourhood, largest surplus
P={'T31':('f10',7,'f05',1,'f03',0.,1000,12,34),'T21':('f03',8,'f06',2,'f04',2237,10000,60,42)}
@njit(cache=True)
def count(d):
    p=np.zeros(d+1,np.int64);p[0]=1
    for a in range(1,d+1):
        for v in range(a,d+1):p[v]+=p[v-a]
    return p[d]
@njit(cache=True)
def listp(d,lw,aloga,lf,K):
    """all partitions of d: sum of a log a, log weight without the classes of one member, number of parts (a = part + 1)"""
    S=np.zeros(K);W=np.zeros(K);Q=np.zeros(K,np.int64);k=0
    if d==0:return S,W,Q
    a=np.zeros(d+2,np.int64);m=np.zeros(d+2,np.int64);n=1;a[0]=d;m[0]=1
    while True:
        s=0.;w=0.;q=0
        for i in range(n):s+=m[i]*aloga[a[i]+1];w+=m[i]*lw[a[i]+1]-lf[m[i]];q+=m[i]
        S[k]=s;W[k]=w;Q[k]=q;k+=1
        # next partition (parts in decreasing order, with multiplicities)
        r=0
        if a[n-1]==1:r=m[n-1];n-=1
        if n==0:break
        v=a[n-1];m[n-1]-=1;r+=v
        if m[n-1]==0:n-=1
        v-=1;c=r//v;a[n]=v;m[n]=c;n+=1;r-=c*v
        if r>0:a[n]=r;m[n]=1;n+=1
    return S,W,Q
class Ent:
    def __init__(s,T):
        s.T=T;s.a,s.pa,s.b,s.pb,s.c,s.pc,s.u,s.w,s.mx=P[T];t=read_table(T);y=np.asarray(t.y);R=t.x[y==0];s.z={c:codes(T,c,R[c].to_numpy(float)).min() for c in(s.a,s.b,s.c)};s.t=t
        ref=t.x.iloc[np.sort(np.asarray(split(t).ref))];n,k,h=s.raw(ref);s.nm=int(max(n.max()*2,64));best=None
        for g in(-4.,-2.,-1.,-.5,0.,.25,.5,.75):
            s.setw(g);l=s.look(n,k,h)[1];l=l[(n-k<=s.mx)&(n>k)].mean()
            if best is None or l>best[0]:best=(l,g)
        s.setw(best[1]);s.sig=best[1];s.ll=best[0];s.mom()
    def raw(s,X):
        f=lambda c:(codes(s.T,c,X[c].to_numpy(float))-s.z[c]).astype(float);return (f(s.a)+s.pa).astype(int),(f(s.b)+s.pb).astype(int),np.rint(f(s.c)+s.pc).astype(int)
    def setw(s,g):
        a=np.arange(s.nm+2.);s.lw=np.zeros(s.nm+2);s.lw[1:]=gammaln(a[1:]-g)-gammaln(1-g)-gammaln(a[1:]+1);s.al=a*np.log(np.maximum(a,1));s.lf=gammaln(a+1);s.L={}
    def look(s,n,k,h):
        """probability of the printed value, smoothed probability, share of possible neighbours, distance to the nearest possible value"""
        d=n-k;N=len(n);o=np.zeros((4,N));o[2]=1;ok=(d>=0)&(d<=s.mx)&(k>=1)&(n<=s.nm);key=np.where(ok,n*1000+k,-1);w=s.w;ke=np.ones(2*w+1)
        for q in np.unique(key[ok]):
            i=np.flatnonzero(key==q);n_,k_=divmod(int(q),1000);e=n_-k_
            if e not in s.L:s.L[e]=listp(e,s.lw,s.al,s.lf,count(e))
            S,W,Q=s.L[e];v=Q<=k_;lp=W[v]-s.lf[k_-Q[v]];lp=np.exp(lp-lp.max());c=np.rint((np.log(n_)-S[v]/n_)*s.u).astype(int);B=int(np.log(n_)*s.u)+4*w+8;p=np.bincount(c+w+1,lp,minlength=B)[:B];p/=p.sum();D=np.convolve(p,ke,'same')/(2*w+1);A=np.convolve((p>0)*1.,ke,'same')/(2*w+1)
            j=np.clip(h[i]+w+1,0,B-1);o[0,i]=p[j];o[1,i]=D[j];o[2,i]=A[j];z=np.flatnonzero(p>0);u=np.searchsorted(z,j);o[3,i]=np.minimum(np.abs(z[np.minimum(u,len(z)-1)]-j),np.abs(z[np.maximum(u-1,0)]-j))
        s.ok=ok;e=1e-3;f=e/(s.u*3.);l=np.log((1-e)*o[0]+f);return o,np.where(ok,l,0.)
    def mom(s):
        """mean and standard deviation of the entropy given n and s for all sizes (recursion over the size of one class)"""
        M=s.nm;W=np.full((M+1,M+1),-np.inf);W[0,0]=0;A=[W]
        # exponential Bell numbers: W(n,k) = log sum over partitions of n into k classes; with the largest-element recursion n W(n,k) = sum_a a w(a) W(n-a,k-1) ... in units of 1/n!
        a=np.arange(1,M+1);lw=s.lw[1:M+1]
        T1=np.zeros((M+1,M+1));T2=np.zeros((M+1,M+1));E=np.zeros((M+1,M+1));E[0,0]=1
        # scaled by exp(-c n) to stay in range
        w=np.exp(lw-lw[0]);x=s.al[1:M+1];lg=np.zeros(M+1)
        for k in range(1,M+1):
            for n in range(k,M+1):
                m=n-k+1;q=E[n-m:n,k-1][::-1]*w[:m]    # a = 1..m: remaining n - a members in k - 1 classes
                z=q.sum()
                if z<=0:continue
                E[n,k]=z;t1=T1[n-m:n,k-1][::-1];t2=T2[n-m:n,k-1][::-1];T1[n,k]=(q*(t1+x[:m])).sum()/z;T2[n,k]=(q*(t2+2*t1*x[:m]+x[:m]**2)).sum()/z
            c=E[:,k].max();E[:,k]/=c
            if k>=M:break
        s.m1=T1;s.m2=T2
    def feats(s,X):
        n,k,h=s.raw(X);o,l=s.look(n,k,h);ok=s.ok;p,D,A,q=o;e=1e-3;lr=np.where(ok,np.log(np.where(D>0,(1-e)*p/np.maximum(D,1e-12),0)+e),0.);ob=np.where(ok,np.where(p>0,1.,-1.),0.)
        N=np.clip(n,1,s.nm);K=np.clip(k,1,N);mu=np.log(N)-s.m1[N,K]/N;sd=np.sqrt(np.maximum(s.m2[N,K]-s.m1[N,K]**2,0))/N;z=np.where(k>n,9.,np.clip((h/s.u-mu)/(sd+.01),-9,9))
        return np.column_stack([lr,ob,np.where(ok,A,1.),np.where(ok,np.minimum(q,5.),-1.),z,np.where(ok,np.maximum(np.log(D+1e-7),-12.),-14.),np.clip(n-k,-5,200)]).astype('f4')
NAMES=['log ratio','kept','sharpness','distance','score','log smooth','surplus']
if __name__=='__main__':
    from scratch.donorlink import rawrows
    if sys.argv[1]=='check':
        from sklearn.metrics import roc_auc_score as auc
        T=sys.argv[2];N=int(sys.argv[3]);m=Ent(T);t=m.t;print(T,'sigma',m.sig,'log lik %.3f'%m.ll);f0=m.feats(t.x.iloc[np.sort(np.asarray(split(t).cal))]);X=pd.concat(rawrows.rows(T,N));g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'].astype(int) for r in range(4)]);f=m.feats(X);ft=m.feats(t.x[np.asarray(t.y)<0])
        for j,nm in enumerate(NAMES):print('%-11s'%nm,'hold-out %5.2f test %5.2f'%(f0[:,j].mean(),ft[:,j].mean()),'| by g',' '.join('%5.2f'%f[g==q,j].mean() if (g==q).any() else '  .  ' for q in range(10)),'| AUC:',' '.join('%.3f'%auc(np.r_[np.ones(len(f0)),np.zeros((g==q).sum())],np.r_[f0[:,j],f[g==q,j]]) if (g==q).any() else '  .  ' for q in range(1,10)))
    else:
        O=Path(sys.argv[1]);O.mkdir(parents=True,exist_ok=True)
        for T in sys.argv[2].split(','):
            m=Ent(T)
            for N in sys.argv[3].split(','):
                f=O/f'z{N}_{T}.npy'
                if not f.exists():np.save(f.with_suffix('.tmp.npy'),np.concatenate([m.feats(x) for x in rawrows.rows(T,int(N))]).astype('f2'));f.with_suffix('.tmp.npy').replace(f)
            print(T,'inputs',sys.argv[3],flush=True)
