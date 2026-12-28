"""Raw column values of the cached rows of simulated batches, all four splits in cache order (the same order as ct/c9z<N>/<T>.npz, query rows included). usage: lkraw.py N T,T,..  -> scratch/links/raw/z<N>_<T>.parquet"""
import sys,time,numpy as np,pandas as pd
from pathlib import Path
from scratch.donorlink.rawrows import rows
N=int(sys.argv[1]);t0=time.time()
for T in sys.argv[2].split(','):
    f=Path(f'scratch/links/raw/z{N}_{T}.parquet')
    if f.exists() or not Path(f'scratch/donorlink/xc/z{N}8a/{T}_3.npz').exists():continue
    X=rows(T,N);d=pd.concat(X,ignore_index=True);d['__r']=np.repeat(np.arange(4),[len(v) for v in X]).astype('i1');d['__g']=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'] for r in range(4)]).astype('i2');t=f.with_suffix('.tmp');d.to_parquet(t,compression='zstd');t.replace(f);print(N,T,len(d),f'{time.time()-t0:.0f}s',flush=True)
