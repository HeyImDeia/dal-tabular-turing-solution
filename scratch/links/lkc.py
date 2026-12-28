"""Inputs from the class version of the many-level category columns (icp4.py): the summary of lkp.feats with these columns replaced, in the densities with the sister context (T36 T23 T06; sources 0 1 2 4 5) and in the own ones (all ten sources), plus the replaced columns themselves. Tables without sister context: own densities only (SIS=0). Rows in cache order.
usage: lkc.py T N,N,.. [PRE=icx] ; env OUT (lkc), MODE (C), SIS (1) -> scratch/links/OUT/z<N>_<T>.npy"""
import sys,os,time,numpy as np,pandas as pd
from pathlib import Path
from scratch.donorlink.evadda import order
from scratch.links.lkp import feats,load
T=sys.argv[1];PRE=sys.argv[3] if len(sys.argv)>3 else 'icx';OUT=Path('scratch/links')/os.environ.get('OUT','lkc');MODE=os.environ.get('MODE','C');SIS=os.environ.get('SIS','1')!='0';OUT.mkdir(exist_ok=True);t0=time.time()
def put(A,B,hi):
    """columns hi of the densities A replaced by B (NaN = not computed)"""
    o={}
    for g,v in A.items():
        v=v.copy()
        if g in B:n=B[g][:,hi];v[:,hi]=np.where(np.isfinite(n),n,v[:,hi])
        o[g]=v
    return o
for N in sys.argv[2].split(','):
    f=OUT/f'z{N}_{T}.npy'
    if f.exists():continue
    o=[]
    for r in range(4):
        hg=pd.read_parquet(f'scratch/donorlink/sim/halfz{N}/{T}_{r}.parquet')['__g'].to_numpy();c,sz,ok=load(f'clown{MODE}z{N}',T,r);hi=np.load(f'scratch/donorlink/dens/clown{MODE}z{N}/{T}_{r}.npz')['hi'];O={}
        for d in('ig14','ig25','igs'):x,s2,k2=load(f'{d}z{N}',T,r);assert (s2==sz).all() and (k2==ok).all();O.update(x)
        O=put(O,c,hi)
        if SIS:
            P,s2,k2=load(f'{PRE}z{N}',T,r);assert (s2==sz).all() and (k2==ok).all();q,s2,k2=load(f'clsis{MODE}z{N}',T,r);assert (s2==sz).all() and (k2==ok).all();P=put(P,q,hi)
        else:P={g:O[g] for g in(0,1,2,4,5)}
        od=order(sz,hg);w=od[ok[od]];F=np.hstack([feats(P,O)]+[O[0][:,hi]]+[O[g][:,hi]-O[0][:,hi] for g in range(1,10)]+([P[g][:,hi]-P[0][:,hi] for g in(1,2,4,5)] if SIS else []))[w];g=np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'];assert len(g)==len(F);o.append(F)
    X=np.concatenate(o).astype('f2');assert np.isfinite(X).all();t=f.with_suffix('.tmp.npy');np.save(t,X);t.replace(f);print(T,N,X.shape,f'{time.time()-t0:.0f}s',flush=True)
