"""Are the simulated batches of the second stage complete? The shell drivers of the simulation write their done files also after an error, so the caches themselves are checked: every table of the batch, every split: 2700 rows of each of the nine generators (the trained ones at least 900, broken rows were removed), the usual number of trained copies, the query rows in full, the rows for the networks (ct) and the parents (vs/par) with the same rows, and no input column that is empty in one batch only.
usage: simcheck.py BATCHLIST [jobs]   (file or string "z232:B z233:C ..", letter = kind of tables: A, B, C, V, M as in mklists.py) ; exit code 1 when something is missing"""
import sys,os,numpy as np
from pathlib import Path
from joblib import Parallel,delayed
from src.data import read_table,TABLES
from src.split import split
D=Path('scratch/donorlink');COP={3:6,6:6,7:4,8:6,9:4}
G={'K':'T36,T23,T06','C':'T27,T14','B':'T17,T25,T31,T03,T32','A':'T38,T15,T30,T13,T28,T16,T26,T08,T33,T19','V':'T20,T37,T07,T21,T18,T01,T35,T04,T10,T02,T05,T11,T12,T09,T22,T24,T29,T34'};HAS={'K':'ABC','C':'ABC','B':'ABM','A':'AM','V':'V'}
def one(N,T):
    n=len(split(read_table(T)).query);e=[];tot=0;w=None
    for r in range(4):
        f=D/f'xc/{N}8a/{T}_{r}.npz'
        if not f.exists():e.append(f'no {f}');continue
        try:
            with np.load(f,allow_pickle=True) as a:g=a['g'];k=a['k'];V=a['V'];c=np.bincount(g,minlength=100)
        except Exception as x:e.append(f'{f} broken: {x}');continue
        if c[99]!=n:e.append(f'{f}: {c[99]} query rows, not {n}')
        if c[0]<30:e.append(f'{f}: {c[0]} reals')
        for h in range(1,10):
            if c[h]!=2700 and not (h in COP and 900<=c[h]<=2700):e.append(f'{f}: {c[h]} rows of G{h}')
            elif h in COP and len(np.unique(k[g==h]))!=COP[h]:e.append(f'{f}: {len(np.unique(k[g==h]))} copies of G{h}')
        if w is not None and w!=V.shape[2]:e.append(f'{f}: other number of inputs')
        w=V.shape[2];tot+=len(g);nz=(np.abs(V[0]).max(0)==0).sum()
        if nz>.2*w:e.append(f'{f}: {nz} of {w} inputs are zero')
    if not e:
        for f,q in((D/f'ct/c9{N}/{T}.npz','g'),(D/f'vs/par/{N}_{T}.npz',None)):
            if not f.exists():e.append(f'no {f}');continue
            with np.load(f) as a:m=len(a[q]) if q else sum(len(a[f'p{r}']) for r in range(4))
            if m!=tot:e.append(f'{f}: {m} rows, not {tot}')
    return N,T,w,e
if __name__=='__main__':
    b=sys.argv[1];b=Path(b).read_text() if Path(b).exists() else b;J=[(z,T) for z,q in (v.split(':') for v in b.split()) for g in G if q in HAS[g] for T in G[g].split(',')];bad=[];W={}
    for N,T,w,e in Parallel(n_jobs=int(sys.argv[2]) if len(sys.argv)>2 else 4)(delayed(one)(*j) for j in J):
        bad+=e
        if w:W.setdefault(T,{}).setdefault(w,[]).append(N)
    for T,d in W.items():
        if len(d)>1:bad.append(f'{T}: different numbers of inputs {d}')
    print(len(J),'pairs of batch and table checked,',len(bad),'problems');[print('  ',v) for v in bad[:40]];sys.exit(bool(bad))
