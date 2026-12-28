"""Exact-structure evidence for any rows of a table: arithmetic checks (lawf), pairwise relations and residue classes (relf), and cells off the measurement grid.
grids(t, ref): per numeric column the grid found on reference reals and whether the generators keep that grid (judged from the unlabelled test rows: generators round a column only when all of their training values lie on the grid).
snapfix(t, ref, x): rounds simulator rows to the grid in exactly those columns. extra(t, ref, x, cref): feature frame. Script: rates per generator. usage: evx.py [tables]"""
import sys,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from src.data import TABLES,read_table
from src.split import split
from src.features.lattice import estimate
from scratch.donorlink.lawf import lawfeats
from scratch.donorlink.relf import relfeats,relations
_G={}
def grids(t,ref):
    if t.name in _G:return _G[t.name]
    o={}
    for c in t.num:
        x=t.x[c].to_numpy(float);e=estimate(x[ref])
        if e.step<=1.9 or e.support<.9:continue
        off=lambda i:(e.decode(x[i])[1]>.8).mean()
        r,q=off(np.flatnonzero(t.y==0)),off(np.flatnonzero(t.y<0));st=2 if len(np.unique(d:=e.decode(x[ref])[0]))>30 and ((d-d.min())%2==0).all() else 1;o[c]=(e,st,q>max(.012,2*r+.004),r,q)
    _G[t.name]=o;return o
def snapfix(t,ref,x,g=None,fit=None,seed=0):
    """simulator rows of a smooth generator (g in 3,5,6,7,8,9): round to the grid where the real generators do; where they do not but our simulator did, put the lost decimals back (uniform within one step), except for cells that are exact copies by construction (G6 at the ends of its own fit, G5/G7 cells equal to frequent real values)"""
    x=x.copy();r=np.random.default_rng([seed,t.index,g or 0])
    for c,(e,st,cont,_,_) in grids(t,ref).items():
        v=x[c].to_numpy(float);d,res=e.decode(v)
        if not cont:
            if st==2:m=e.decode(t.x[c].to_numpy(float)[ref])[0].min();d=m+2*np.rint((d-m)/2)
            x[c]=np.round((e.origin+d*e.step)/1e6,6)
        elif (res>.8).mean()<.12:
            k=np.zeros(len(v),bool)
            if g==6 and fit is not None:
                for u in np.unique(fit):i=np.flatnonzero(fit==u);k[i]=(v[i]==v[i].min())|(v[i]==v[i].max())
            if g in(5,7):
                u,cn=np.unique(np.round(t.x[c].to_numpy(float)[ref],6),return_counts=True);j=np.searchsorted(u,np.round(v,6)).clip(0,len(u)-1);k=(u[j]==np.round(v,6))&(cn[j]>=(3 if g==7 else 1))
            x[c]=np.where(k,v,np.round(v+r.uniform(-.5,.5,len(v))*e.step/1e6,6))
    return x
def offgrid(t,ref,x):
    o={}
    for c,(e,st,cont,r,q) in grids(t,ref).items():
        if cont and r<.08:o[f'off_{c}']=(e.decode(x[c].to_numpy(float))[1]>.8).astype(float)
    if not o:return pd.DataFrame(index=x.index)
    M=np.stack(list(o.values()),1);k=list(o);w=np.argsort([-grids(t,ref)[c[4:]][4] for c in k])[:5];return pd.DataFrame({**{k[i]:M[:,i] for i in w},'offsum':M.sum(1)},index=x.index)
def extra(t,ref,x,cref=None,skip=('cntlik','unseenpairs','fd')):
    """x must have a unique index"""
    return pd.concat([lawfeats(t,ref,x,cref=cref,skip=skip),relfeats(t,ref,x),offgrid(t,ref,x)],axis=1)
if __name__=='__main__':
    from scratch.donorlink.pools import frame
    from joblib import Parallel,delayed
    def one(n):
        t=read_table(n);s=split(t);sr=np.sort(s.ref);cols=list(t.x.columns);ref=t.x.iloc[sr].reset_index(drop=True);S={0:t.x.iloc[np.setdiff1d(np.flatnonzero(t.y==0),s.ref)]};G=grids(t,sr)
        for g in range(1,10):f=frame(n,g,cols,ref,list(t.num)).sample(800,random_state=0)[cols].reset_index(drop=True);S[g]=snapfix(t,sr,f,g) if g in(3,5,6,7,8,9) else f
        S.update({f'lab{g}':t.x[t.y==g] for g in range(1,10) if (t.y==g).any()});return n,{c:(round(r,3),round(q,3)) for c,(e,st,ct,r,q) in G.items() if ct},[c for c,v in G.items() if v[1]==2],pd.DataFrame({k:offgrid(t,sr,v).mean() for k,v in S.items()})
    for n,c,two,Z in Parallel(n_jobs=9)(delayed(one)(n) for n in (sys.argv[1].split(',') if len(sys.argv)>1 else TABLES)):
        if c or two:print('=====',n,'columns left continuous (off-grid share reals, test):',c,'double step',two);print(Z.round(2).to_string())
