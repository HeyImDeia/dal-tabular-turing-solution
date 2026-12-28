"""Fine structure of single number columns: does a value have the arithmetic of real values (last digits, simple fractions), compared with slightly shifted copies of real values? LightGBM per column on residues, smallest denominators and the size of the value, trained on the reference reals against shifted copies; output = its log-odds.
Second version: exact grids (codes).
usage: fine2.py check T,T N [threads] ; fine2.py OUTDIR T,T N,N,.. [threads] -> OUTDIR/z<N>_<T>.npy (one column per number column with structure + their sum)"""
import os,sys,time;import numpy as np,pandas as pd,lightgbm as lgb,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from src.data import read_table
from src.split import split
from scratch.links.unit3 import codes
from scratch.links.grid3 import load as gl
from scratch.links.hidn import small
G=gl()
MODS=(2,3,4,5,6,7,8,9,10,12,16,20,25,50,60,100,125,1000);QM=300
import pickle
KS=pickle.load(open('scratch/links/kspec.pkl','rb'))
class Col:
    """codes = whole numbers on the exact decimal grid (grids.pkl); period and zero of fractions from hidn.py, hidden periods of the last digits from kspec.py"""
    def __init__(s,T,c,v):
        s.T,s.c=T,c;k=codes(T,c,v);s.g=G.get((T,c));s.u=None;s.ok=False
        if k is None or np.ptp(k)<40:return
        f=Path(f'scratch/links/hidn/{T}.pkl')
        if f.exists():
            d=pickle.load(open(f,'rb'))['cols'].get(c)
            if d:s.u=(int(d['P']),int(d['m']))
        s.ok=True;s.k0=int(k.min());s.v0=np.sort(k);q=np.quantile(k,[.1,.25,.5,.75,.9]);s.iqr=max(q[3]-q[1],(q[4]-q[0])/2,4);s.ph=KS.get((T,c),[])[:4]
    def F(s,k):
        """k = codes"""
        z=np.maximum(k-s.k0,-10**6);o=[np.searchsorted(s.v0,k)/len(s.v0)]+[z%m for m in MODS if s.v0[-1]-s.v0[0]>2*m];o+=[np.sum([z%10**j==0 for j in range(1,5)],0)]+[(k*p+a+.5)%1. for p,h,a in s.ph]
        if s.u is not None:P,m=s.u;q=small(k.astype(np.int64),P,m,QM);r=((k-m)%P)/P;o+=[q,np.round(r*np.minimum(q,QM)),np.log(q*q/P)]
        return np.column_stack(o)
    def shift(s,v,rg):
        """shifted copies: distance between 1 step and 6 % of the spread; stays on the grid"""
        d=s.iqr*.06*np.exp(-rg.exponential(.7,len(v)))*rg.choice([-1,1],len(v));d=np.where(np.abs(d)<1,np.sign(d)*rg.integers(1,4,len(v)),np.round(d)).astype(np.int64);x=v+d;return np.where((x<s.v0[0])|(x>s.v0[-1]),v-d,x)
    def fit(s,R,nn=6,seed=0,K=5):
        """K models, each without the values of one fold (a value never profits from itself)"""
        rg=np.random.default_rng(seed);R=np.asarray(R).astype(np.int64);s.uv,inv=np.unique(R,return_inverse=True);s.uf=rg.permutation(len(s.uv))%K;fo=s.uf[inv];s.m=[]
        for j in range(K):
            r=R[fo!=j];x=np.r_[r,np.concatenate([s.shift(r,rg) for _ in range(nn)])];y=np.r_[np.ones(len(r)),np.zeros(nn*len(r))];w=np.r_[np.full(len(r),nn),np.ones(nn*len(r))].astype(float)
            s.m.append(lgb.train(dict(objective='binary',learning_rate=.06,num_leaves=7,min_data_in_leaf=max(20,len(x)//150),lambda_l2=20,feature_fraction=.5,bagging_fraction=.7,bagging_freq=1,verbose=-1,num_threads=1,seed=j),lgb.Dataset(s.F(x),label=y,weight=w),120))
        return s
    def llr(s,k):
        u,inv=np.unique(np.asarray(k).astype(np.int64),return_inverse=True);f=s.F(u);P=np.stack([m.predict(f,raw_score=True) for m in s.m],1);i=np.clip(np.searchsorted(s.uv,u),0,len(s.uv)-1);hit=s.uv[i]==u
        return np.where(hit,P[np.arange(len(u)),s.uf[i]],P.mean(1))[inv]
def au(a,b):r=pd.Series(np.r_[a,b]).rank().to_numpy();return (r[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b)
def load(T):
    t=read_table(T);y=np.asarray(t.y);s=split(t);ref=np.zeros(len(y),bool);ref[np.asarray(s.ref)]=True;q=np.zeros(len(y),bool);q[np.asarray(s.query)]=True;return t,y,ref,q
if __name__=='__main__':
    from joblib import Parallel,delayed
    from scratch.donorlink import rawrows
    def check(T,N):
        t,y,ref,q=load(T);X=rawrows.rows(T,N);g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'].astype(int) for r in range(4)]);X=pd.concat(X,ignore_index=True);H=t.x[q&(y==0)];rg=np.random.default_rng(5);out=[];S=[0,0]
        for c in t.num:
            R0=t.x[c].to_numpy(float)[ref];k=Col(T,c,R0)
            if not k.ok:continue
            R=codes(T,c,R0);k.fit(R);h=codes(T,c,H[c]);a=k.llr(h);j=au(a,k.llr(np.concatenate([k.shift(h,rg) for _ in range(8)])));b=k.llr(codes(T,c,X[c]));A=[au(a,b[g==i]) if (g==i).sum()>9 else np.nan for i in range(1,10)];S[0]=S[0]+a;S[1]=S[1]+b;out.append((j,f"{T} {c:4s} {'frac' if k.u else '    '} against shifted {j:.3f} | G1..G9 "+' '.join('  . ' if np.isnan(z) else f'{z:.2f}' for z in A)+f" | cached reals {au(a,b[g==0]):.2f}"))
        o=[z for j,z in out if j>.53]
        if out:o.append(f"{T} SUM of {len(out)} columns | G1..G9 "+' '.join(f'{au(S[0],S[1][g==i]):.2f}' if (g==i).sum()>9 else '  . ' for i in range(1,10))+f" | cached reals {au(S[0],S[1][g==0]):.2f} | {len(H)} hold-out reals")
        return o
    if sys.argv[1]=='check':
        for o in Parallel(n_jobs=int(sys.argv[4]) if len(sys.argv)>4 else 4)(delayed(check)(T,int(sys.argv[3])) for T in sys.argv[2].split(',')):print('\n'.join(o),flush=True)
        sys.exit()
    D=Path(sys.argv[1]);D.mkdir(exist_ok=True,parents=True);Ts=sys.argv[2].split(',');Ns=[int(n) for n in sys.argv[3].split(',')];t0=time.time()
    def model(T):
        """columns whose arithmetic separates reference reals (cross-fitted) from shifted copies"""
        t,y,ref,q=load(T);rg=np.random.default_rng(11);M=[]
        for c in t.num:
            R0=t.x[c].to_numpy(float)[ref];k=Col(T,c,R0)
            if not k.ok:continue
            R=codes(T,c,R0);k.fit(R);j=au(k.llr(R),k.llr(np.concatenate([k.shift(R,rg) for _ in range(6)])))
            if j>.53:M.append((j,c,k))
        M.sort(key=lambda z:-z[0]);return M
    def feats(M,X):
        L=np.column_stack([k.llr(codes(k.T,c,X[c])) for _,c,k in M]);w=np.array([j for j,_,_ in M]);return np.column_stack([L[:,:12],L.sum(1),L[:,w>.57].sum(1) if (w>.57).any() else L[:,0]])
    def one(T):
        J=[n for n in Ns if not (D/f'z{n}_{T}.npy').exists()]
        if not J:return
        M=model(T);o=[f'{T} '+' '.join(f'{c}:{j:.3f}' for j,c,_ in M)]
        if not M:return o[0]+' nothing'
        for n in J:F=np.concatenate([feats(M,x) for x in rawrows.rows(T,n)]);f=D/f'z{n}_{T}.npy';np.save(f.with_suffix('.tmp.npy'),F.astype('f2'));f.with_suffix('.tmp.npy').replace(f)
        return o[0]+f' | {F.shape} {time.time()-t0:.0f}s'
    for o in Parallel(n_jobs=int(sys.argv[4]) if len(sys.argv)>4 else 4)(delayed(one)(T) for T in Ts):
        if o:print(o,flush=True)
