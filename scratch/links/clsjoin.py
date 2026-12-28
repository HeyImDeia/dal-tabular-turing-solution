"""Joins further inputs behind the extra inputs the trainers read: ADD = folders in scratch/links joined by + (lkc = text columns as classes, lkc.py). Tables without any of them get hard links to their old files, so one folder holds every table. A table must have the files of a folder in all its batches or in none.
usage (folder of the build): clsjoin.py "z232:B z233:C .."|FILE IN OUT T,T|all -> scratch/links/OUT/z<N>_<T>.npy ; env ADD (lkc), NEED = tables that must have further inputs (T,T; stops if one has none, e.g. because lkc.py was not run)"""
import sys,os,numpy as np
from pathlib import Path
S=Path('scratch/links');BL,I,O,TB=sys.argv[1:5];BL=Path(BL).read_text() if Path(BL).exists() else BL;ADD=os.environ.get('ADD','lkc').split('+');Z=[q.split(':') for q in BL.split()]
G=dict(C='T36,T23,T06,T14,T27',B='T17,T31,T03,T25,T32',A='T13,T16,T26,T08,T28,T15,T30,T33,T38,T19',V='T20,T37,T07,T21,T18,T01,T35,T04,T10,T02,T05,T11,T12,T09,T22,T24,T29,T34');HAS=dict(A='CBA',B='CB',C='C',V='V',M='BA');(S/O).mkdir(parents=True,exist_ok=True);J={}
for z,q in Z:
    for T in ','.join(G[g] for g in HAS[q]).split(','):
        if TB=='all' or T in TB.split(','):J.setdefault(T,[]).append(f'{z}_{T}.npy')
have={T:{a:[(S/a/m).exists() for m in v] for a in ADD} for T,v in J.items()};bad=[f'{T} {a} {sum(h)} of {len(h)}' for T,v in have.items() for a,h in v.items() if 0<sum(h)<len(h)]+[m for v in J.values() for m in v if not (S/I/m).exists()]
bad+=[f'{T} has no further inputs' for T in os.environ.get('NEED','').split(',') if T and not (T in have and any(all(h) for h in have[T].values()))]
if bad:print('ERROR incomplete:',bad[:20]);sys.exit(1)
W={}
for T,v in J.items():
    use=[a for a in ADD if all(have[T][a])]
    for m in v:
        f=S/O/m;a=S/I/m
        if not f.exists():
            if use:
                x=[np.load(a)]+[np.load(S/u/m) for u in use];assert len({len(q) for q in x})==1,m;x=np.hstack(x).astype('f2');assert np.isfinite(x).all(),m;t=f.with_suffix('.tmp.npy');np.save(t,x);t.replace(f)
            else:os.link(a,f)
        W.setdefault(T,set()).add(np.load(f,mmap_mode='r').shape[1])
    assert len(W[T])==1,(T,W[T])
print(f'{I} -> {O}: tables {len(J)}, batches {len(Z)};',' '.join(f'{T}:{"+".join(a for a in ADD if all(have[T][a]))}' for T in J if any(all(h) for h in have[T].values())) or 'no new inputs')
