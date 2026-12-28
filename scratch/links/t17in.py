"""Table 17: all five number columns describe one group of n whole numbers. f08 = a / n; f14 = b / (n - 1) = mean of n - 1 whole numbers d >= 0 and f10 = their sample standard deviation, so f10^2 (n - 2) + b^2 / (n - 1) = sum of d^2 is a whole number of the parity of b; f04 = standard error of the mean of n whole numbers, so f04^2 n^2 (n - 1) = Q is whole and -Q is a square modulo n; f02 = Shannon entropy (natural log, four decimals) of the counts of the n values in at most ten classes, the largest count is a. For n up to 75 all partitions of n with largest part a are listed: f02 must be one of their entropies.
Every column gets its likelihood ratio (against a smooth density) for each n; p(n) and the shares of rows that obey come from the reference reals (EM).
Inputs: log ratios of the columns given the others (sums over n), log ratio of the entropy at the best n, whether the deviation and the error fit there, how sharp these tests are, posterior of n.
usage: t17in.py check N ; t17in.py OUTDIR N,N"""
import sys;import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from numba import njit
from src.data import read_table
from src.split import split
from scratch.links.unit3 import codes
T='T17';NM=1500;N4=140
SQ=np.zeros((N4+1,N4+1),np.bool_);RHO=np.ones(N4+1)
for _n in range(2,N4+1):
    _q=(-(np.arange(_n)**2))%_n;SQ[_n,_q]=True;RHO[_n]=len(np.unique(_q))/_n
@njit(nogil=True,cache=True)
def l10(f,b,m):
    V=f*f*(m-1);t=f*1e-4*(m-1)*1.03+1e-9
    if t>=1:return 1.,t,0.
    z=V+b*b/m-b;z=abs(z-2*np.rint(z/2));return (1./t if z<=t else 0.),t,z/t
@njit(nogil=True,cache=True)
def l4(e,n,SQ,RHO):
    if n>=len(RHO):return 1.,99.
    h=n*n*(n-1.);Q=e*e*h;t=e*1e-5*h*1.03+1e-9;ex=2*t*RHO[n]
    if ex>8:return 1.,ex
    c=0
    for q in range(int(np.ceil(Q-t)),int(np.floor(Q+t))+1):c+=SQ[n,q%n]
    return c/ex,ex
@njit(nogil=True,cache=True)
def run(P8,F14,F10,F4,pn,s,SQ,RHO,O,post,acc):
    R=len(P8);N=len(pn)
    for i in range(R):
        p=P8[i]*1e-5;g=F14[i]*1e-5;f=F10[i]*1e-4;e=F4[i]*1e-5;S=np.zeros(16);bw=0.;bn=4;ln=0.;S0=0.
        for n in range(4,N):
            v=pn[n]
            if v<=0:continue
            m=n-1;u=p*n;h8=abs(u-np.rint(u))<=.505e-5*n;u=g*m;b=np.rint(u);h14=abs(u-b)<=.505e-5*m
            w8=1e5/n if h8 else 0.;w14=1e5/m if h14 else 0.;w10=1.;w4=1.
            if h14 and b>0 and f>0:w10=l10(f,b,m)[0]
            if e>0:w4=l4(e,n,SQ,RHO)[0]
            q8=s[0]*w8+1-s[0];q14=s[1]*w14+1-s[1];q10=s[2]*w10+1-s[2];q4=s[3]*w4+1-s[3]
            for k in range(16):
                z=v
                if k&1:z*=q8
                if k&2:z*=q14
                if k&4:z*=q10 if k&2 else 1.
                if k&8:z*=q4
                S[k]+=z
            z=v*q8*q14*q10*q4;ln+=z*np.log(n)
            if z>bw:bw=z;bn=n
        T_=S[15];L=np.log(np.maximum(S,1e-300))
        O[i,0]=L[15]-L[1]-L[2]-L[8]      # all against separate columns
        O[i,1]=L[6]-L[2]                 # deviation given mean
        O[i,2]=L[7]-L[3]                 # deviation given mean and share
        O[i,3]=L[7]-L[6]-L[1]            # share given mean and deviation
        O[i,4]=L[9]-L[1]-L[8]            # error with share
        O[i,5]=L[10]-L[2]-L[8]           # error with mean
        O[i,6]=L[15]-L[7]-L[8]           # error given the other three
        O[i,7]=L[14]-L[6]-L[8]           # error given mean and deviation
        O[i,8]=L[15]-L[14]-L[1]          # share given the other three
        O[i,9]=ln/T_;O[i,10]=bw/T_
        b=np.rint(g*(bn-1));a,t,r=l10(f,b,bn-1) if f>0 else (1.,1.,0.);O[i,11]=min(r,3.);O[i,12]=np.log(min(max(t,1e-4),1.));a,ex=l4(e,bn,SQ,RHO) if e>0 else (1.,99.);O[i,13]=min(a,3.) if ex<3 else 1.;O[i,14]=np.log(min(max(ex,1e-3),8.));O[i,15]=bn
@njit(nogil=True,cache=True)
def tab(P,g,f,e,sh,SQ,RHO):
    R=len(P);Q=np.ones((4,R,NM+1))
    for i in range(R):
        for n in range(4,NM+1):
            m=n-1;u=P[i]*1e-5*n;Q[0,i,n]=sh[0]*(1e5/n if abs(u-np.rint(u))<=.505e-5*n else 0.)+1-sh[0];u=g[i]*1e-5*m;b=np.rint(u);h=abs(u-b)<=.505e-5*m;Q[1,i,n]=sh[1]*(1e5/m if h else 0.)+1-sh[1]
            if h and b>0 and f[i]>0:Q[2,i,n]=sh[2]*l10(f[i]*1e-4,b,m)[0]+1-sh[2]
            if n<=N4 and e[i]>0:Q[3,i,n]=sh[3]*l4(e[i]*1e-5,n,SQ,RHO)[0]+1-sh[3]
    return Q
KC=10;NE=75;HM=24000
@njit(nogil=True,cache=True)
def ents(n,c,K,w,lg,fa):
    """adds the weight (number of orderings into K classes) of every partition of n with largest part c to the entropy codes w"""
    w[:]=0;pk=np.zeros(K+2,np.int64);cnt=np.zeros(K+2,np.int64)
    # stack of (part size, multiplicity); depth-first over decreasing parts
    m=np.zeros(K+2,np.int64);S=np.zeros(K+2);W=np.zeros(K+2);u=np.zeros(K+2,np.int64);ln=np.log(n*1.)
    for r in range(1,min(n//c,K)+1):
        d=0;pk[0]=c;m[0]=n-r*c;S[0]=r*lg[c];W[0]=fa[K]/fa[r];u[0]=r
        if m[0]==0:
            w[int(np.floor((ln-S[0]/n)*1e4+.5))]+=W[0]/fa[K-u[0]];continue
        # next level: choose the next smaller part size k and its multiplicity q >= 1
        d=1;pk[1]=min(c-1,m[0]);cnt[1]=0
        while d>=1:
            k=pk[d];rest=m[d-1]
            if k<1 or rest>k*(K-u[d-1]):d-=1;continue_=True
            else:continue_=False
            if continue_:
                if d>=1:
                    cnt[d]+=0
                continue
            cnt[d]+=1;q=cnt[d]
            if q*k>rest or u[d-1]+q>K:
                pk[d]=k-1;cnt[d]=0;continue
            m[d]=rest-q*k;S[d]=S[d-1]+q*lg[k];W[d]=W[d-1]/fa[q];u[d]=u[d-1]+q
            if m[d]==0:w[int(np.floor((ln-S[d]/n)*1e4+.5))]+=W[d]/fa[K-u[d]]
            elif u[d]<K and d<K:
                d+=1;pk[d]=min(k-1,m[d-1]);cnt[d]=0
_ent={}
def entlr(n,c):
    """log ratio of every entropy code against a smooth density, and the share of codes nearby that can occur"""
    if (n,c) not in _ent:
        lg=np.array([0.]+[k*np.log(k) for k in range(1,NE+1)]);fa=np.cumprod(np.r_[1.,np.arange(1,KC+3)]);w=np.zeros(HM);ents(n,c,KC,w,lg,fa);w/=max(w.sum(),1e-300);on=(w>0).astype(float);f=lambda v,b:(lambda C,i:(C[np.minimum(i+b+1,HM)]-C[np.maximum(i-b,0)])/(np.minimum(i+b+1,HM)-np.maximum(i-b,0)))(np.r_[0,np.cumsum(v)],np.arange(HM));sm=.98*f(w,250)+.02/12000;co=f(on,250);_ent[n,c]=(np.log(.97*(.9*w+.1*on/max(on.sum(),1))/sm+.03).astype('f4'),co.astype('f4'))
    return _ent[n,c]
class M:
    def __init__(s,say=True):
        t=read_table(T);R=t.x[np.asarray(t.y)==0];s.z={c:codes(T,c,R[c].to_numpy(float)).min() for c in('f10','f14','f04')};X=s.raw(t.x.iloc[np.sort(np.asarray(split(t).ref))]);N=np.arange(NM+1);pn=np.where(N>=4,1./np.maximum(N,1),0);pn/=pn.sum();s.s=np.array([.97,.97,.95,.95])
        for it in range(12):
            Q=s.table(X,s.s);W=np.prod(Q,0)*pn;W/=W.sum(1,keepdims=True);h=W.sum(0);c=np.r_[0,np.cumsum(h)];lo=(N/1.25).astype(int);hi=np.minimum((N*1.25).astype(int)+1,NM+1);l=(c[hi]-c[lo])/np.maximum(hi-lo,1);a=np.minimum(1,h/(h+3))
            pn=a*h+(1-a)*l+1e-6;pn[:4]=0;pn/=pn.sum()
            for k in range(4):
                q=Q[k];one=(q-(1-s.s[k]))/q;s.s[k]=np.clip(((W*one).sum()+1)/(len(W)+2),.05,.995)
        s.pn=pn;s.z2=codes(T,'f02',R.f02.to_numpy(float)).min()
        if say:b=W.argmax(1);print('shares that obey',s.s.round(3),'median n',np.median(b),'certain',(W.max(1)>.9).mean().round(3))
    def table(s,X,sh):return tab(*X,sh,SQ,RHO)
    def raw(s,X):k={c:codes(T,c,X[c].to_numpy(float)) for c in('f08','f10','f14','f04')};return ((k['f08']-67149)%100000).astype(float),(k['f14']-s.z['f14']).astype(float).clip(0),(k['f10']-s.z['f10']).astype(float).clip(0),(k['f04']-s.z['f04']).astype(float).clip(0)
    def feats(s,X):
        a,b,c,d=s.raw(X);O=np.zeros((len(a),19));run(a,b,c,d,s.pn,s.s,SQ,RHO,O,None,np.zeros((1,1)))
        # entropy of the class counts at the best n
        h=(codes(T,'f02',X.f02.to_numpy(float))-s.z2+4101).astype(int).clip(0,HM-1);n=O[:,15].astype(int);k=np.rint(a*1e-5*n).astype(int);w=np.abs(a*1e-5*n-k)<=.505e-5*n;O[:,16:]=0
        for i in np.flatnonzero((n<=NE)&(k>0)&(k<=n)&w):l,co=entlr(int(n[i]),int(k[i]));O[i,16]=l[h[i]]*O[i,10];O[i,17]=np.log(co[h[i]]+1e-3);O[i,18]=np.sign(l[h[i]]+3.4)
        O[:,15]=np.log(np.maximum(O[:,15],1));return np.clip(O,-15,15).astype('f4')
NAMES=['all four','dev|mean','dev|mean,share','share|mean,dev','err,share','err,mean','err|others','err|mean,dev','share|others','log n','certain','dev residual','dev sharp','err fits','err sharp','best n','entropy','ent coverage','ent possible']
if __name__=='__main__':
    m=M();from scratch.donorlink import rawrows
    if sys.argv[1]=='check':
        from sklearn.metrics import roc_auc_score as auc
        N=int(sys.argv[2]);t=read_table(T);f0=m.feats(t.x.iloc[np.sort(np.asarray(split(t).cal))]);X=pd.concat(rawrows.rows(T,N));g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'].astype(int) for r in range(4)]);f=m.feats(X)
        for j,nm in enumerate(NAMES):print('%-14s'%nm,'hold-out mean %5.2f'%f0[:,j].mean(),'| by g',' '.join('%5.2f'%f[g==q,j].mean() if (g==q).any() else '  .  ' for q in range(10)),'| AUC:',' '.join('%.3f'%auc(np.r_[np.ones(len(f0)),np.zeros((g==q).sum())],np.r_[f0[:,j],f[g==q,j]]) if (g==q).any() else '  .  ' for q in range(1,10)))
    else:
        O=Path(sys.argv[1]);O.mkdir(exist_ok=True)
        for N in sys.argv[2].split(','):
            if not (O/f'z{N}_{T}.npy').exists():np.save(O/f'z{N}_{T}.npy',np.concatenate([m.feats(x) for x in rawrows.rows(T,int(N))]).astype('f2'))
        print(T,'inputs',sys.argv[2])
