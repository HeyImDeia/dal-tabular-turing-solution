"""One folder with summary and per-column columns together, for addk.py. usage: kk.py IN[,IN2] OUT jobs [tables]"""
import sys,numpy as np
from pathlib import Path
from joblib import Parallel,delayed
from src.data import TABLES
R=Path('scratch/donorlink/dens');I,O,nj=sys.argv[1].split(','),sys.argv[2],int(sys.argv[3]);TT=sys.argv[4].split(',') if len(sys.argv)>4 else list(TABLES)
def one(T,r):
    f=R/O/f'{T}_{r}.npz'
    if f.exists():return 0
    Z=[np.load(R/i/f'{T}_{r}.npz') for i in I];assert all(np.array_equal(z['ok'],Z[0]['ok']) for z in Z);f.parent.mkdir(parents=True,exist_ok=True);np.savez(f,sz=Z[0]['sz'],ok=Z[0]['ok'],k=np.hstack([z[q] for z in Z for q in('k','k2')]));return 1
print(sum(Parallel(n_jobs=nj)(delayed(one)(T,r) for T in TT for r in range(4))),'files')
