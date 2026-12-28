"""Only the inputs from the pooled in-context densities (second part of lkp.py), rows in cache order, for test benches (ADD=lkq). usage: lkq.py T N,N,.. [PRE=igq] -> scratch/links/OUT/z<N>_<T>.npy (env OUT, default lkq)"""
import sys,numpy as np,pandas as pd,time
from pathlib import Path
from scratch.donorlink.evadda import order
from scratch.links.lkp import feats,load
T=sys.argv[1];PRE=sys.argv[3] if len(sys.argv)>3 else 'igq';OUT=Path('scratch/links')/__import__('os').environ.get('OUT','lkq');OUT.mkdir(exist_ok=True);t0=time.time()
for N in sys.argv[2].split(','):
    f=OUT/f'z{N}_{T}.npy'
    if f.exists():continue
    o=[]
    for r in range(4):
        hg=pd.read_parquet(f'scratch/donorlink/sim/halfz{N}/{T}_{r}.parquet')['__g'].to_numpy();P,sz,ok=load(f'{PRE}z{N}',T,r);O={}
        for d in('ig14','ig25','igs'):x,s2,k2=load(f'{d}z{N}',T,r);assert (s2==sz).all() and (k2==ok).all();O.update(x)
        od=order(sz,hg);w=od[ok[od]];F=feats(P,O)[w];g=np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'];assert len(g)==len(F);o.append(F)
    X=np.concatenate(o).astype('f2');assert np.isfinite(X).all();t=f.with_suffix('.tmp.npy');np.save(t,X);t.replace(f);print(T,N,X.shape,f'{time.time()-t0:.0f}s',flush=True)
