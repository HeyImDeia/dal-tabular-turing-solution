"""New columns of the record model (rul3.py, last 18) and of the twin check (twv.py, last 12) of the linked tables side by side, without the columns both files begin with.
usage (folder of the build): recjoin.py T N,N,.. RULFOLDER TWINFOLDER OUTFOLDER (names in scratch/links) -> OUTFOLDER/z<N>_<T>.npy"""
import sys,numpy as np
from pathlib import Path
T,NS,A,B,O=sys.argv[1:6];S=Path('scratch/links');(S/O).mkdir(exist_ok=True)
for N in NS.split(','):
    f=S/O/f'z{N}_{T}.npy'
    if f.exists():continue
    a,b=(np.load(S/d/f'z{N}_{T}.npy') for d in(A,B));k=a.shape[1]-18;assert b.shape[1]==k+12 and len(a)==len(b) and np.array_equal(a[:,:k],b[:,:k],equal_nan=True),f;z=np.hstack([a[:,k:],b[:,k:]]).astype('f2');assert np.isfinite(z).all(),f
    t=f.with_suffix('.tmp.npy');np.save(t,z);t.replace(f)
print('record inputs',T,len(NS.split(',')),'batches,',z.shape[1] if 'z' in globals() else 30,'columns')
