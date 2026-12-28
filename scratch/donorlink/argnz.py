"""TabularARGN (G9, engine defaults) in disjoint worlds (worlds.py): KC fits per split and fold, virtual rare levels, rare token suppressed at sampling (replacement method SAMPLE). CPU, one thread per worker.
env HEDGE=1: the second copy of every world is trained less (fewer epochs or larger batches), because labelled G9 rows of some tables keep less dependence between columns than default fits (depslope.py).
env G9BIN=1 (use it always from 2026-12-23 on): numeric columns are encoded in bins unless the engine treats them as categories. Without it the engine picks its digit encoding for columns whose integer codes here have at most 3 digits, and the copies keep far too much dependence between such columns (argncal.py, g9slope.py: labelled and test rows of the real G9 keep almost none).
usage: REPOFF=.. .venv-llm python argnz.py POOLSET KC rows_per_copy scored_rows_per_copy seed workers tables|all"""
import sys,time,os,warnings;warnings.filterwarnings('ignore');sys.path.insert(0,'.');os.environ['CUDA_VISIBLE_DEVICES']='-1'
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np,pandas as pd
def binned(z,num):
    """columns that the engine would encode by digits or bins -> always bins (columns with fewer than 100 values, all of them frequent, stay categories)"""
    return {c:'TABULAR_NUMERIC_BINNED' for c in num if z[c].nunique()>=100 or z[c].value_counts().min()<6}
def one(a):
    OUT,T,k,KC,N,NP,seed=a;f=Path('scratch/donorlink/sim')/OUT/'g9'/'parts'/f'{T}_{k}.parquet'
    if f.exists():return T,k,0.
    t0=time.time();import torch;torch.set_num_threads(1)
    from mostlyai.engine import TabularARGN,analysis as _a
    from mostlyai.engine._tabular import encoding as _e
    _a.cpu_count=_e.cpu_count=lambda *z:1
    from src.data import read_table
    from src.generate import encode,decode
    from scratch.donorlink.vlev import sizes,apply as vapply,merge as vmerge
    from scratch.donorlink.worlds import size,sample
    t=read_table(T);r=np.random.default_rng([seed,t.index,k]);w=k//KC;m=size(T,(1.,1.1,.95)[k%KC%3]);h=t.x.iloc[sample(T,w//2,w%2,m,[seed,t.index,k,1])].reset_index(drop=True);torch.manual_seed(seed*1000+k);np.random.seed(seed*1000+k);z,codec=encode(h,t.num);z=z.copy()
    for c in t.cat:z[c]=vapply(z[c],sizes(t.x[np.asarray(t.y)==0][c]),r).astype(str)
    kw=[dict(max_epochs=10),dict(batch_size=512),dict(max_epochs=20),dict(max_epochs=20,batch_size=512)][(w//2+2*(w%2))%4] if os.environ.get('HEDGE') and k%KC==1 else {}
    if os.environ.get('G9BIN'):kw['tgt_encoding_types']=binned(z,t.num)
    M=TabularARGN(verbose=0,**kw);M.fit(z);g=M.sample(n_samples=N+20,rare_category_replacement_method='SAMPLE')[list(z.columns)].reset_index(drop=True)
    for c in t.num:
        g[c]=pd.to_numeric(g[c],errors='coerce')
        if c in codec:g[c]=np.rint(g[c])
    g=g.dropna()[:N];s=decode(g,codec,t.num)
    for c in t.cat:s[c]=vmerge(s[c])
    s=s[list(t.x.columns)].reset_index(drop=True);s['__k'],s['__r'],s['__c'],s['__p']=k,w//2,w%2,(np.arange(len(s))<NP).astype(int);s.to_parquet(f)
    try:M.close()
    except Exception:pass
    return T,k,time.time()-t0
if __name__=='__main__':
    from scratch.donorlink.worlds import ORDER
    OUT,KC,N,NP,seed,W=sys.argv[1],*map(int,sys.argv[2:7]);TT=ORDER if sys.argv[7]=='all' else sys.argv[7].split(',');d=Path('scratch/donorlink/sim')/OUT/'g9';(d/'parts').mkdir(parents=True,exist_ok=True);t0=time.time();left={T:8*KC for T in TT}
    with ProcessPoolExecutor(W) as ex:
        for i,f in enumerate(as_completed([ex.submit(one,(OUT,T,k,KC,N,NP,seed)) for T in TT for k in range(8*KC)])):
            try:T,k,s=f.result()
            except Exception as e:print('ERROR',repr(e)[:300],flush=True);continue
            left[T]-=1
            if left[T]==0:pd.concat([pd.read_parquet(d/'parts'/f'{T}_{k}.parquet') for k in range(8*KC)],ignore_index=True).to_parquet(d/f'{T}.parquet');print(OUT,T,'complete',i+1,'fits',f'last {s:.0f}s total {time.time()-t0:.0f}s',flush=True)
