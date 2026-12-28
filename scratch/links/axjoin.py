"""Joins all extra inputs of a table into one file per batch: comparison with the sister tables (links.sh / lk5run.sh), exact arithmetic of the raw numbers (arith.sh: h3 hidden group sizes, pg pair relations, tr relations of three columns, pw relations with counts, f2 last digits, fo formulas of single tables) and, for T36 T23 T06, overlap (lk7.py) and whole-number rule (rul.py). Every table must have the same parts in all its batches; T36 T23 T06 get the same number of columns (the rule columns are filled up with zeros) because joint models learn from all three.
usage: axjoin.py "z232:B z233:C .."|FILE LKF LKF5 AXDIR OUT OUT5 -> OUT/z<N>_<T>.npy (detectors, all models of the other tables), OUT5/z<N>_<T>.npy (attribution of T36 T23 T06); switches the tables on (scratch/links/lk/<T>.on)"""
import sys,numpy as np
from pathlib import Path
BL,LF,L5,AX,O,O5=sys.argv[1:7];BL=Path(BL).read_text() if Path(BL).exists() else BL;Z=[q.split(':') for q in BL.split()];LF,L5,AX,O,O5=map(Path,(LF,L5,AX,O,O5));O.mkdir(exist_ok=True,parents=True);O5.mkdir(exist_ok=True,parents=True)
G=dict(C='T36,T23,T06,T14,T27',B='T17,T31,T03,T25,T32',A='T13,T16,T26,T08,T28,T15,T30,T33,T38,T19',V='T20,T37,T07,T21,T18,T01,T35,T04,T10,T02,T05,T11,T12,T09,T22,T24,T29,T34');HAS=dict(A='CBA',B='CB',C='C',V='V',M='BA');K=('T36','T23','T06');RW=9;W={};bad=0
for z,q in Z:
    N=z[1:]
    for T in ','.join(G[g] for g in HAS[q]).split(','):
        nm=f'z{N}_{T}.npy';p={d:np.load(AX/d/nm) for d in('h3','pg','tr','pw','f2','fo') if (AX/d/nm).exists()} if T not in K else {}
        if T in K:
            a,b=np.load(LF/nm),np.load(L5/nm);ov=np.load(AX/'ov'/nm)[:,b.shape[1]:];ru=np.load(AX/'ru'/nm)[:,b.shape[1]:];ru=np.hstack([ru,np.zeros((len(ru),RW-ru.shape[1]),ru.dtype)]);s=[('ov',ov),('ru',ru)];P=[('lkf',a)]+s;np.save(O5/nm,np.hstack([b]+[v for _,v in s]).astype('f2'))
        else:P=([('lkf',np.load(LF/nm))] if (LF/nm).exists() else [])+list(p.items())
        if not P:sig=()
        else:
            assert len({len(v) for _,v in P})==1,(T,N,[(k,len(v)) for k,v in P]);np.save(O/nm,np.hstack([v for _,v in P]).astype('f2'));sig=tuple((k,v.shape[1]) for k,v in P)
        W.setdefault(T,set()).add(sig)
for T,s in sorted(W.items()):
    on=Path('scratch/links/lk')/f'{T}.on'
    if len(s)>1:print('ERROR different parts',T,s);bad=1
    elif s=={()}:print(T,'no extra inputs')
    else:on.parent.mkdir(exist_ok=True);on.touch();print(T,*[f'{k}:{n}' for k,n in list(s)[0]])
w={sum(n for _,n in list(W[T])[0]) for T in K if T in W}
if len(w)>1:print('ERROR widths of the linked tables',w);bad=1
sys.exit(bad)
