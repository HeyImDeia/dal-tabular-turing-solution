"""Arithmetic inputs of the T17 twin batches: joins the parts of arith.sh (same order as axjoin.py) and checks them against the normal batch N1. usage (folder of the build): axj17.py N1 [T] -> scratch/links/<OUT>/z<N1+300>_<T>.npy for every folder in env LKOUT (lkx lkw, only those that hold the normal batch)"""
import sys,os,numpy as np
from pathlib import Path
N1=int(sys.argv[1]);T=sys.argv[2] if len(sys.argv)>2 else 'T17';N=N1+300;A=Path('scratch/links/ax');P=[d for d in('h3','pg','tr','pw','f2','fo') if (A/d/f'z{N1}_{T}.npy').exists()];X=np.hstack([np.load(A/d/f'z{N}_{T}.npy') for d in P]).astype('f2');n=sum(len(np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g']) for r in range(4));assert len(X)==n,(len(X),n);assert np.isfinite(X).all();k=0
for o in os.environ.get('LKOUT','lkx lkw').split():
    f=Path('scratch/links')/o/f'z{N1}_{T}.npy'
    if not f.exists():continue
    Y=np.load(f);assert Y.shape[1]==X.shape[1],(o,Y.shape,X.shape);g=f.with_name(f'z{N}_{T}.npy');assert not g.exists(),g;np.save(g,X);k+=1
    ga=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'].astype(int) for r in range(4)]);gb=np.concatenate([np.load(f'scratch/donorlink/xc/z{N1}8a/{T}_{r}.npz',allow_pickle=True)['g'].astype(int) for r in range(4)]);d=[]
    for c in range(1,10):
        a,b=X[ga==c].astype(float),Y[gb==c].astype(float);d.append(f'G{c} {np.sqrt((((a.mean(0)-b.mean(0))/np.maximum(b.std(0),.05))**2).mean()):.2f}')
    print(T,N,'->',o,X.shape,'parts',P,'| root mean square shift against the normal batch in sd:',' '.join(d),'| rows of the test (class 99) equal:',float(np.abs(X[ga==99].astype(float)-Y[gb==99].astype(float)).max()))
assert k,'no folder holds the normal batch'
