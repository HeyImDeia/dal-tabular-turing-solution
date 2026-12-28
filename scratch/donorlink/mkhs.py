"""Size of the generators' hidden training sample per table from a composition: (visible reals + expected real test rows) / 3.
Table T36 lies on a border: TVAE makes one training step per epoch up to 500 rows and two above. Its labelled G3 rows have rare levels at 5-6 %, as copies trained on 464 rows, not .6-2 % as copies trained on 510 rows (simcmp.py), so its size is capped at CAP.
usage: mkhs.py COMPOSITION OUT.npz"""
import sys,os,numpy as np
from src.data import TABLES,read_table
from scratch.donorlink import cbase as b
C=np.load(f'scratch/donorlink/post10_{sys.argv[1]}.npz')['C'][:,-9:];o={};assert not os.path.exists(sys.argv[2]),sys.argv[2]
for i,T in enumerate(TABLES):y=np.asarray(read_table(T).y);o[T]=((y==0).sum()+(y==-1).sum()-C[i].sum())/3
CAP=dict(T36=485)
for T,v in CAP.items():o[T]=min(o[T],v)
np.savez(sys.argv[2],**o);print(' '.join(f'{T}:{v:.0f}' for T,v in o.items()))
