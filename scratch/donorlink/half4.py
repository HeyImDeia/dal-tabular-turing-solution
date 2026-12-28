"""Corrected G1 rows. G1 = rank noise: a real row of H, every numeric value moved to the observed value at rank +- noise (SD .0355 of the sample size, reflected at the ends), every category redrawn from its marginal with probability about .15-.2.
Copies a half2/half3 file and replaces its G1 rows (same positions, three settings of equal size). usage: half4.py half2 half4 | half4.py half3 half5"""
import sys,numpy as np,pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
R=Path('scratch/donorlink/sim');CF=['m=rk;k=20;w=.0355;ds=gau;pc=.17','m=rk;k=20;w=.0615;pc=.15','m=rk;k=20;w=.0615;pc=.2']
def one(a):
    src,dst,n,rep=a;f=R/dst/f'{n}_{rep}.parquet'
    if f.exists():return n
    from src.data import read_table
    from src.split import split
    from scratch.donorlink.half2 import halves_of
    from scratch.donorlink.mixgen import mix
    t=read_table(n);cols=list(t.x.columns);ref=t.x.iloc[np.sort(split(t).ref)][cols].reset_index(drop=True);_,B=halves_of(n,rep,len(ref));H=ref.iloc[B].reset_index(drop=True);h=pd.read_parquet(R/src/f'{n}_{rep}.parquet');m=(h.__g==1).to_numpy();k=int(m.sum());assert m[:k].all() and k%3==0
    x=pd.concat([mix(H,list(t.num),c,k//3,[41 if src=='half2' else 43,t.index,rep,i])[cols].assign(__g=1,__k=i) for i,c in enumerate(CF)],ignore_index=True)
    for q in t.cat:x[q]=x[q].astype(str)
    o=pd.concat([x[h.columns],h.iloc[k:]],ignore_index=True)
    for c in h.columns:o[c]=o[c].astype(h[c].dtype)
    o.to_parquet(f);return n
if __name__=='__main__':
    from src.data import TABLES
    src,dst=sys.argv[1:3];(R/dst).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(10) as ex:print(len(list(ex.map(one,[(src,dst,n,r) for r in range(4) for n in TABLES],chunksize=2))),'files')
