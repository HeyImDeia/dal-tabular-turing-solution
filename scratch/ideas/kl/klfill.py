"""Part KL for all tables and rows, as avgg.py wants it (like wn/fill.py): rows that klatt.py has judged get the mean log probability over its views, all other rows and tables the blend of the other attribution parts, which leaves the result there as it was.
usage: klfill.py KLTAG OUTTAG "TXF1*1+NSF1*.5+NSF2*.5" (attribution parts and weights as in fuse10.sh, "NEW|OLD*w" allowed) -> scratch/g6hunt/pred/<OUTTAG>/<T>.npz ; the detector part of kldet.py (ten classes) the same way with the detector parts: klfill.py KDNX20 KDNX20 "DXXNX20*1+NDXNX20*1"."""
import sys;sys.path.insert(0,'.');import numpy as np
from pathlib import Path
from src.data import TABLES
P=Path('scratch/g6hunt/pred');D,OUT,SP=Path('scratch/donorlink/kl')/sys.argv[1],P/sys.argv[2],[(a.split('*')[0],float((a.split('*')+['1'])[1])) for a in sys.argv[3].replace(' ','').split('+')];OUT.mkdir(parents=True,exist_ok=True);n=[]
def pick(t,T):
    for q in t.split('|'):
        if (P/q/f'{T}.npz').exists():return q
    raise SystemExit(f'part missing: {t} {T}')
nz=lambda L:np.exp(L-L.max(1,keepdims=True))/np.exp(L-L.max(1,keepdims=True)).sum(1,keepdims=True)
for T in TABLES:
    p=nz(sum(w*np.log(np.load(P/pick(t,T)/f'{T}.npz')['P'].astype(float)+1e-6).mean(0) for t,w in SP)/sum(w for _,w in SP));f=D/f'{T}.npz'
    if f.exists():z=np.load(f);q=nz(np.log(z['P'].astype(float)+1e-6).mean(0));p[z['rows']]=q if q.shape[1]==10 else np.c_[np.zeros(len(q)),q];n.append(T)
    np.savez_compressed(OUT/f'{T}.npz',P=p[None].astype('f4'))
print('tables with context models',len(n),' '.join(n),'neutral',len(TABLES)-len(n),'->',OUT)
