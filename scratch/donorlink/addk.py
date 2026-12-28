"""Append evidence columns stored in the kde1.py layout (dens/DIR/<T>_<r>.npz with sz, ok, k) to a cache whose unscored rows were dropped (evadda.py). usage: addk.py CACHE NEW DIR[,DIR] jobs [tables]"""
import sys,os,time,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from pathlib import Path
from joblib import Parallel,delayed
from scratch.donorlink.evadda import order,ROOT
def make(T,old,new,dirs):
    import warnings;warnings.filterwarnings('ignore')
    from sklearn.preprocessing import PowerTransformer
    HD=Path('scratch/donorlink/sim')/os.environ.get('HALFDIR','half6')
    for r in range(4):
        p=ROOT/new/f'{T}_{r}.npz'
        if p.exists():continue
        a=np.load(ROOT/old/f'{T}_{r}.npz',allow_pickle=True);g=a['g'];hg=pd.read_parquet(HD/f'{T}_{r}.parquet')['__g'].to_numpy();X=[];nm=[]
        for d in dirs:
            z=np.load(f'scratch/donorlink/dens/{d}/{T}_{r}.npz',allow_pickle=True);od=order(z['sz'],hg);x=z['k'][od][z['ok'][od]].astype(float);assert len(x)==len(g),(T,r,d,len(x),len(g));X.append(x);nm+=[f'{d}_{i}' for i in range(x.shape[1])]
        X=np.nan_to_num(np.column_stack(X));rg=np.random.default_rng([int(T[1:]),r,7]);w=np.concatenate([(lambda i:rg.choice(i,min(400,len(i)),replace=False))(np.flatnonzero(g==q)) for q in range(10)]);mu,sd=X[w].mean(0),X[w].std(0)+1e-9;Z=np.clip((X-mu)/sd,-60,60);lo,hi=Z[w].min(0),Z[w].max(0);pt=PowerTransformer().fit(Z[w]);Y=np.clip(np.nan_to_num(pt.transform(np.clip(Z,lo,hi))),-60,60);V=a['V'];kw=dict(sel=a['sel']) if 'sel' in a.files else {}
        np.savez(p,V=np.stack([np.concatenate([V[v],(Z if v%2==0 else Y).astype('f2')],1) for v in range(4)]),g=g,k=a['k'],nx=int(a['nx'])+X.shape[1],names=np.r_[a['names'],np.array(nm)],**kw)
    return T
if __name__=='__main__':
    from src.data import TABLES
    old,new,dirs,nj=sys.argv[1:5];TB=sys.argv[5].split(',') if len(sys.argv)>5 else list(TABLES);(ROOT/new).mkdir(parents=True,exist_ok=True);t0=time.time();print(len(Parallel(n_jobs=int(nj))(delayed(make)(T,old,new,dirs.split(',')) for T in TB)),'tables',f'{time.time()-t0:.0f}s')
