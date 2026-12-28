"""Table 38: f03 names an entity (the same value comes back in 44 % of the rows; rows with the same value agree far better than rows with neighbouring values: f07 .68 against .23, amounts .83 against 1.5 in log units). A row put together from two hidden rows (G2) keeps f03 from one and f07 and the amounts from the other.
Inputs per row: known real rows with the same f03 in the allowed context: log likelihood ratios of f07, the amount (f05), f02, f08, f01+f06 under "same entity" (counts of the entity, shrunk to its neighbours) against the neighbours in f03; the neighbours against all rows; number of rows, distance to the closest and to the mean amount.
usage: t38in.py check N ; t38in.py OUTDIR N,N"""
import sys;import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from numba import njit
from src.data import read_table
from src.split import split
T='T38';CAT=['f07','f02','f08','f01','f06'];NN=40;W=14
@njit(nogil=True,cache=True)
def run(kv,ka,am,ca,KV,AM,CA,nl,own,kap,ks,s1,s2,w1,h,O):
    """KV sorted keys of the context; am = log amount; ca = category codes; own: position of the row itself in the context or -1"""
    n=len(kv);N=len(KV);C=ca.shape[1]
    c1=.3989422804/s1;c2=.3989422804/s2;ch=.3989422804/h
    tot=np.zeros((C,int(nl.max())))
    for j in range(N):
        for c in range(C):tot[c,CA[j,c]]+=1
    for i in range(n):
        lo=ka[i,0];hi=ka[i,1];sk=own[i]
        a=lo-1;b=hi;m=0;qc=np.zeros((C,tot.shape[1]));qa=0.;x=am[i]
        while m<NN and (a>=0 or b<N):
            if b>=N or (a>=0 and kv[i]-KV[a]<=KV[b]-kv[i]):j=a;a-=1
            else:j=b;b+=1
            m+=1;u=(x-AM[j])/h;qa+=ch*np.exp(-.5*u*u)
            for c in range(C):qc[c,CA[j,c]]+=1
        ga=0.
        for j in range(0,N,7):
            u=(x-AM[j])/h;ga+=ch*np.exp(-.5*u*u)
        ga=ga/len(range(0,N,7))+1e-4;q=(qa+8*ga)/(m+8);g=0;pa=0.;near=9.;mean=0.;pc=np.zeros((C,tot.shape[1]))
        for j in range(lo,hi):
            if j==sk:continue
            g+=1;d=x-AM[j];pa+=w1*c1*np.exp(-.5*(d/s1)**2)+(1-w1)*c2*np.exp(-.5*(d/s2)**2);near=min(near,abs(d));mean+=AM[j]
            for c in range(C):pc[c,CA[j,c]]+=1
        O[i,0]=np.log1p(g);O[i,1]=np.log(((pa+ks*q)/(g+ks))/q) if g else 0.;O[i,2]=np.log(q/ga);s=0.;z=0.
        for c in range(C):
            v=ca[i,c];r=(tot[c,v]+.5)/(N+.5*nl[c]);qq=(qc[c,v]+4*r)/(m+4);e=np.log((pc[c,v]+kap[c]*qq)/(g+kap[c])/qq) if g else 0.;l=np.log(qq/r)
            if c<3:O[i,3+c]=e;O[i,7+c]=l
            else:O[i,6]+=e;s+=l
            z+=e
        O[i,10]=O[i,1]+O[i,3];O[i,11]=O[i,1]+z;O[i,12]=near if g else -1.;O[i,13]=x-mean/g if g else 0.
class Ent:
    def __init__(s):
        t=read_table(T);s.t=t;y=np.asarray(t.y);s.ref=np.sort(np.asarray(split(t).ref));R=t.x[y==0];lo=R.f05.to_numpy(float).min();s.lo=lo;s.lv=[{v:i for i,v in enumerate(sorted(R[c].astype(str).unique()))} for c in CAT];s.nl=np.array([len(l)+1 for l in s.lv]);s.sc=None
        X=t.x.iloc[s.ref];A=s.code(X);s.par=None;best=None
        d=[]
        k,a,c=A;o=np.argsort(k,kind='stable');K=k[o];Q=a[o];u,st,ct=np.unique(K,return_index=True,return_counts=True)
        for f,m in zip(st,ct):
            if 2<=m<=60:
                z=Q[f:f+m];d.append(np.abs(z[:,None]-z[None])[np.triu_indices(m,1)])
        d=np.concatenate(d);s.d=d
        # parameters by leave-one-out likelihood on the reference reals
        P=dict(kap=np.array([1.,1.,1.,1.,1.]),ks=1.,s1=.15,s2=.9,w1=.4)
        def ll(P,j):return s.score(X,X,P,own=True)[:,j].mean()
        for it in range(2):
            for nm,gr,j in (('s1',(.02,.05,.1,.2,.35),1),('s2',(.5,.8,1.1,1.5),1),('w1',(.15,.3,.45,.6),1),('ks',(.3,.7,1.5,3.,6.),1)):P[nm]=max(gr,key=lambda v:ll({**P,nm:v},j))
        for c in range(3):
            def f(v):q=P['kap'].copy();q[c]=v;return ll({**P,'kap':q},3+c)
            P['kap'][c]=max((.2,.5,1.,2.,4.,8.),key=f)
        for v in (max((.2,.5,1.,2.,4.,8.),key=lambda v:ll({**P,'kap':np.r_[P['kap'][:3],v,v]},6)),):P['kap'][3:]=v
        s.P=P
    def code(s,X):
        a=np.log(np.maximum(X.f05.to_numpy(float)-s.lo,0)+3e-6);return X.f03.to_numpy(float),a,np.column_stack([X[c].astype(str).map(l).fillna(len(l)).to_numpy(int) for c,l in zip(CAT,s.lv)])
    def score(s,X,C,P=None,own=False):
        P=P or s.P;k,a,c=s.code(X);KV,AM,CA=s.code(C);o=np.argsort(KV,kind='stable');KV,AM,CA=KV[o],AM[o],CA[o];ow=np.full(len(k),-1)
        if own:ow[o]=np.arange(len(o))
        r=np.column_stack([np.searchsorted(KV,k,'left'),np.searchsorted(KV,k,'right')]);O=np.zeros((len(k),W));run(k,r,a,c,KV,AM,CA,s.nl,ow,P['kap'],P['ks'],P['s1'],P['s2'],P['w1'],.35,O);return O
def feats(N,s):
    from scratch.links.lk5 import rowsf
    X,F,ctx=rowsf(T,N);O=[]
    for r in range(4):
        o=np.zeros((len(X[r]),W))
        for c in(0,1):
            e=np.flatnonzero(F[r]==c)
            if len(e):o[e]=s.score(X[r].iloc[e],s.t.x.iloc[ctx[r,c]])
        O.append(o)
    return np.concatenate(O).astype('f4')
if __name__=='__main__':
    s=Ent();print('settings',{k:np.round(v,2).tolist() if hasattr(v,'tolist') else v for k,v in s.P.items()},flush=True)
    if sys.argv[1]=='check':
        N=int(sys.argv[2]);G=feats(N,s);g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'].astype(int) for r in range(4)]);y=np.asarray(s.t.y)[np.asarray(split(s.t).query)];H=np.zeros(len(g),bool);H[g==99]=np.tile(y==0,4)
        au=lambda a,b:(lambda r:(r[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(pd.Series(np.r_[a,b]).rank().to_numpy())
        for j,nm in enumerate('count;amount;amount smooth;f07;f02;f08;f01+f06;f07 smooth;f02 smooth;f08 smooth;amount+f07;all;nearest;difference'.split(';')):print(f'{nm:14s} hold-out {G[H,j].mean():6.3f} sim reals {G[g==0,j].mean():6.3f} |',' '.join(f'{au(G[H,j],G[g==c,j]):.3f}' if (g==c).any() else '  .  ' for c in range(1,10)))
    else:
        D=Path(sys.argv[1]);D.mkdir(exist_ok=True,parents=True)
        for N in map(int,sys.argv[2].split(',')):
            f=D/f'z{N}_{T}.npy'
            if f.exists():continue
            G=feats(N,s).astype('f2');np.save(f.with_suffix('.tmp.npy'),G);f.with_suffix('.tmp.npy').replace(f);print(N,G.shape,flush=True)
