"""ARF (G7, arfpy defaults) in disjoint worlds (worlds.py): KC fits per split and fold, virtual rare levels, values clipped to the range of all real rows. Work queue over (table, fit).
usage: REPOFF=.. .venv-gen python arfz.py POOLSET KC rows_per_copy scored_rows_per_copy seed workers tables|all"""
import sys,time,os,warnings;warnings.filterwarnings('ignore');sys.path.insert(0,'.')
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np,pandas as pd
def one(a):
    OUT,T,k,KC,N,NP,seed=a;f=Path('scratch/donorlink/sim')/OUT/'g7'/'parts'/f'{T}_{k}.parquet'
    if f.exists():return T,k,0.
    import warnings;warnings.filterwarnings('ignore')
    if not hasattr(np,'in1d'):np.in1d=np.isin
    from arfpy import arf
    from src.data import read_table
    from src.generate import encode,decode
    from scratch.donorlink.vlev import sizes,apply as vapply,merge as vmerge
    from scratch.donorlink.worlds import size,sample,limits
    t0=time.time();t=read_table(T);num,cat=list(t.num),list(t.cat);r=np.random.default_rng([seed,t.index,k]);w=k//KC;m=size(T,(1.,1.1,.95)[k%KC%3]);h=t.x.iloc[sample(T,w//2,w%2,m,[seed,t.index,k,1])].reset_index(drop=True);z,codec=encode(h,num);z=z.copy()
    for c in cat:z[c]=pd.Series(vapply(z[c],sizes(t.x[np.asarray(t.y)==0][c]),r)).astype('category')
    for c in codec:z[c]=z[c].astype(float)
    sd=seed*1000+k;np.random.seed(sd);M=arf.arf(x=z,verbose=False,random_state=sd) if 'random_state' in arf.arf.__init__.__code__.co_varnames else arf.arf(x=z,verbose=False);M.forde();g=M.forge(n=N)
    for c in codec:g[c]=np.rint(g[c].astype(float))
    for c in cat:g[c]=g[c].astype(str)
    g=decode(g,codec,num)[list(t.x.columns)].reset_index(drop=True);o=0.
    if num:lo,hi=limits(T);v=g[num].to_numpy(float);o=((v<lo)|(v>hi)).any(1).mean();g[num]=np.clip(v,lo,hi)
    for c in cat:g[c]=vmerge(g[c])
    g['__k'],g['__r'],g['__c'],g['__p']=k,w//2,w%2,(np.arange(len(g))<NP).astype(int);g.to_parquet(f);return T,k,time.time()-t0
if __name__=='__main__':
    from scratch.donorlink.worlds import ORDER
    OUT,KC,N,NP,seed,W=sys.argv[1],*map(int,sys.argv[2:7]);TT=ORDER if sys.argv[7]=='all' else sys.argv[7].split(',');d=Path('scratch/donorlink/sim')/OUT/'g7';(d/'parts').mkdir(parents=True,exist_ok=True);t0=time.time();left={T:8*KC for T in TT}
    with ProcessPoolExecutor(W) as ex:
        for i,f in enumerate(as_completed([ex.submit(one,(OUT,T,k,KC,N,NP,seed)) for T in TT for k in range(8*KC)])):
            try:T,k,s=f.result()
            except Exception as e:print('ERROR',repr(e)[:300],flush=True);continue
            left[T]-=1
            if left[T]==0:pd.concat([pd.read_parquet(d/'parts'/f'{T}_{k}.parquet') for k in range(8*KC)],ignore_index=True).to_parquet(d/f'{T}.parquet');print(OUT,T,'complete',i+1,'fits',f'last {s:.0f}s total {time.time()-t0:.0f}s',flush=True)
