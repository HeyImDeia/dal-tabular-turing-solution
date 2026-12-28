"""Weighted geometric mean of model parts with own weights for every table group. Groups: K = T36 T23 T06, C = T14 T27, B = T17 T31 T03 T25 T32, A = T13 T16 T26 T08 T28 T15 T30 T33 T38 T19, V = the other 18 tables. "NEW|OLD*w" = the first of the named parts that holds the table (one part with weight w). Parts that do not hold a table are left out (at least one must); with STRICT=1 this is an error.
usage: avgg.py OUT "K=TAG*w+TAG*w;C=..;B=..;A=..;V=.." -> scratch/g6hunt/pred/<OUT>/<T>.npz (one view, ten classes)"""
import os,sys,numpy as np
from pathlib import Path
from src.data import TABLES
P=Path('scratch/g6hunt/pred');GR=dict(K='T36 T23 T06',C='T14 T27',B='T17 T31 T03 T25 T32',A='T13 T16 T26 T08 T28 T15 T30 T33 T38 T19');GR={g:v.split() for g,v in GR.items()};GR['V']=[T for T in TABLES if not any(T in v for v in GR.values())]
def pick(t,T):
    """first of the parts a|b|c that holds the table"""
    for q in t.split('|'):
        if (P/q/f'{T}.npz').exists():return q
def main(out,spec):
    S=dict(s.split('=',1) for s in spec.replace(' ','').split(';') if s);assert set(S)==set(GR),(sorted(S),'need K C B A V');(P/out).mkdir(exist_ok=True,parents=True);R={};strict=bool(os.environ.get('STRICT'))
    for g,TT in GR.items():
        W=[(a.split('*')[0],float((a.split('*')+['1'])[1])) for a in S[g].split('+')]
        for T in TT:
            U=[(pick(t,T),w) for t,w in W if w>0];assert all(t for t,_ in U) or not strict,(T,W);U=[(t,w) for t,w in U if t];assert U,(T,W);s=sum(w for _,w in U);L=sum(w*np.log(np.load(P/t/f'{T}.npz')['P'].astype(float)+1e-6).mean(0) for t,w in U)/s;p=np.exp(L-L.max(1,keepdims=True));p/=p.sum(1,keepdims=True);np.savez_compressed(P/out/f'{T}.npz',P=p[None].astype('f'));R.setdefault((g,' '.join(f'{t}*{w:g}' for t,w in U)),[]).append(T)
    for (g,u),T in R.items():print(out,g,u,len(T),'tables' if len(T)>6 else ' '.join(T))
if __name__=='__main__':main(*sys.argv[1:3])
