"""Raw values (table columns) of the cached rows of a batch, in cache order. rows(T, N) -> [DataFrame for split r = 0..3]; settings of the batch as in sev2.sh"""
import os,sys
def rows(T,N,splits=(0,1,2,3),fold=False):
    os.environ.update(REPOFF=str(4+4*N),POOLSET=f'z{N}',HALFDIR=f'halfz{N}',VL='1',G5FILE='1',G9BIN='1',AUG=f'augz{N}')
    if N>=200:os.environ['MCZ']='3000'
    for m in [m for m in list(sys.modules) if m.startswith('scratch.donorlink.') and m.split('.')[-1] in('icrows','worlds','pools','half2','igfeat','evadda','icga','augctx','vlev')]:del sys.modules[m]
    import numpy as np,pandas as pd
    from pathlib import Path
    from scratch.donorlink.icrows import table
    from scratch.donorlink.evadda import order
    from scratch.donorlink.igfeat import load
    o=[]
    for r in splits:
        hg=pd.read_parquet(Path('scratch/donorlink/sim')/f'halfz{N}'/f'{T}_{r}.parquet')['__g'].to_numpy();_,sz,ok=load(T,r,[f'ig14z{N}']);od=order(sz,hg);w=od[ok[od]];p=table(T,r);X=p['D'].iloc[p['nA']:].reset_index(drop=True).iloc[w].reset_index(drop=True);g=np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'];assert len(X)==len(g);o.append((X,np.asarray(p['fold'])[p['nA']:][w]) if fold else X)   # fold: context fold c of the row's world (worlds.py)
    return o
