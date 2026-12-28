"""REAL rows of a linked table as further rows of class 0 for the detector of T, step 1 (PC, light): the visible reals of the sister S in the coordinates of T (exact maps, poolx.py; only sisters that have every column of T) and, for every normal batch N1, half split r and context fold c, whether the row has a full match (= its own record) among the CONTEXT of that surrounding (half A of the reference reals + context fold of surely real test rows). Rows are only scored in surroundings that do not hold their record.
usage: siselig.py T S "232 235" -> scratch/ideas/t/sis/<T>_<S>_all.npz (c_<column>, pos = row of S, elig_<N1> rows x 4 x 2, mvis / mhold / mtest = match with a visible reference real, a hold-out real, a test or labelled row)"""
import sys,os,numpy as np
from pathlib import Path
from src.data import read_table
from src.split import split
from scratch.links import poolx as P
from scratch.links.lk import code
from scratch.links.pool import match,certain
from scratch.donorlink.half2 import halves_of
T,S,BB=sys.argv[1],sys.argv[2],sys.argv[3].split();O=Path('scratch/ideas/t/sis');O.mkdir(parents=True,exist_ok=True);t=read_table(T);y=np.asarray(t.y);s=split(t);sr=np.sort(s.ref);q=np.asarray(s.query);cols=list(t.x.columns);num=list(t.num);d,z=P.translate(T,S);assert (d['__miss']=='').all(),'a column is missing'
for c in num:d[c]=d[c].astype(float).round(6)
m=lambda pos:match(T,code(T,t.x.iloc[pos].reset_index(drop=True)),S,z).any(0);o=dict(mvis=m(sr),mhold=m(q[y[q]==0]),mtest=m(q[y[q]<0]),mlab=m(q[y[q]>0]))
for b in BB:
    os.environ['REPOFF']=str(4+4*int(b));a=np.load(f'scratch/donorlink/augz{b}.npz');E,Ef=q[a[T+'_e']],a[T+'_f'];L=np.zeros((len(d),4,2),bool)
    for r in range(4):
        ia,ib=halves_of(T,r,len(sr))
        for c in(0,1):L[:,r,c]=~m(np.r_[sr[ia],E[Ef==c]])
    o['elig_'+b]=L;print(T,'<-',S,'batch',b,'rows',len(d),'context',len(ia),'+',int((Ef==0).sum()),'usable per surrounding',L.sum(0).ravel().tolist(),'usable somewhere',int(L.any((1,2)).sum()),flush=True)
new=~(o['mvis']|o['mhold']|o['mtest']|o['mlab']);print('match a reference real',int(o['mvis'].sum()),'hold-out',int(o['mhold'].sum()),'test row',int(o['mtest'].sum()),'labelled',int(o['mlab'].sum()),'| no match at all',int(new.sum()))
np.savez_compressed(O/f'{T}_{S}_all.npz',cols=np.array(cols),num=np.array(num),pos=np.flatnonzero(certain(S)),**o,**{'c_'+c:(d[c].to_numpy(float) if c in num else d[c].astype(str).to_numpy().astype(str)) for c in cols});print('SISELIGDONE')
