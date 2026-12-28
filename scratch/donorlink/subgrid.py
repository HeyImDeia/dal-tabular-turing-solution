"""Rounding rule of the real generators per column, read from unlabelled test rows. For a column whose reals lie on a grid but whose generators leave it: does the output lie on a finer grid step/K (decimal rounding in original units)? Also lists columns without an accepted grid. subgrid(t, ref) -> {column: K or 0}. usage: subgrid.py"""
import sys,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from src.features.lattice import estimate
KS=(2,3,4,5,6,7,8,9,10,12,15,16,20,25,30,40,50,75,80,100,125,150,200,250,300,400,500,600,800,1000)
_S={}
def subgrid(t,ref):
    if t.name in _S:return _S[t.name]
    from scratch.donorlink.evx import grids
    o={};te=t.y<0
    for c,(e,st,cont,r,q) in grids(t,ref).items():
        if not cont:continue
        v=t.x[c].to_numpy(float)[te];d,res=e.decode(v);v=v[res>.8];k=(np.round(v*1e6)-e.origin)/e.step;fr=k-np.floor(k);best=(0,0,0);n=len(v)
        for K in KS:
            u=e.step/K
            if u<2.6 or n<12:break
            tol=1.05;h=(np.abs(fr*K-np.rint(fr*K))*u<=tol).mean();ch=min(1,(2*tol)/u);z=(h-ch)/max(1-ch,1e-9)
            if z>.85:best=(K,h,ch);break
            if z>best[1] and best[0]==0:pass
        o[c]=best+(n,)
    _S[t.name]=o;return o
if __name__=='__main__':
    from joblib import Parallel,delayed
    from src.data import TABLES
    def one(T):
        import warnings;warnings.filterwarnings('ignore')
        from src.data import read_table
        from src.split import split
        from scratch.donorlink.evx import grids
        from scratch.donorlink.subgrid import subgrid
        t=read_table(T);s=split(t);sr=np.sort(s.ref);G=grids(t,sr);S=subgrid(t,sr);L=[]
        for c in t.num:
            if c in G:continue
            v=t.x[c].to_numpy(float);e=estimate(v[sr]);off=lambda i:(e.decode(v[i])[1]>.8).mean();L.append((c,round(e.step,2),round(e.support,3),round(off(np.flatnonzero(t.y==0)),3),round(off(np.flatnonzero(t.y<0)),3),len(np.unique(v[sr]))))
        return T,{c:(round(G[c][0].step,1),round(G[c][3],3),round(G[c][4],3))+S[c] for c in S},L
    for T,S,L in Parallel(n_jobs=9)(delayed(one)(T) for T in TABLES):
        print('=====',T);print('  off-grid columns: ',' '.join(f"{c}[step {a} real {r} test {q} -> K={K} hit {h:.2f} chance {ch:.2f} n {n}]" for c,(a,r,q,K,h,ch,n) in S.items()));print('  no accepted grid (step, support, off reals, off test, levels):',L)
