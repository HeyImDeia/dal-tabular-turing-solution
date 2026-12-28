"""Evidence version 3: corrected rounding of simulator rows and more grid columns.
Rounding rule of the real generators (read from unlabelled test rows): a column is rounded to the data grid only if every training value lies on it; otherwise values are rounded to a finer decimal grid = step/K in original units (K found exactly in 17 columns), or left at six decimals.
grids3(t, ref) -> {col: (lattice, step multiple, continuous?, off-grid share reals, test, K)}; snap3: simulator rows; g5free: SMOTE rows of a half split regenerated without grid rounding in those columns; off3: evidence columns; extra3: all evidence."""
import warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from src.features.lattice import estimate
from scratch.donorlink.lawf import lawfeats
from scratch.donorlink.relf import relfeats
from scratch.donorlink.lawx import lawx
from scratch.donorlink.lookf import look
from scratch.donorlink.subgrid import KS
_G={}
def grids3(t,ref):
    if t.name in _G:return _G[t.name]
    o={};R0,T0=np.flatnonzero(t.y==0),np.flatnonzero(t.y<0)
    for c in t.num:
        x=t.x[c].to_numpy(float);e=estimate(x[ref])
        if e.step<=1.9:continue
        off=lambda i:float((e.decode(x[i])[1]>.8).mean());r,q=off(R0),off(T0)
        if not(e.support>=.9 or (e.support>=.7 and r<=.17)):continue
        st=2 if len(np.unique(d:=e.decode(x[ref])[0]))>30 and ((d-d.min())%2==0).all() else 1;cont=q>max(.012,min(2*r,r+.03)+.004);K=0
        if cont:
            v=x[T0];v=v[e.decode(v)[1]>.8];k=(np.round(v*1e6)-e.origin)/e.step;fr=k-np.floor(k)
            for k_ in KS:
                u=e.step/k_
                if u<2.6 or len(v)<12:break
                h=(np.abs(fr*k_-np.rint(fr*k_))*u<=1.05).mean();ch=min(1,2.1/u)
                if h>.985 and (h-ch)>.85*(1-ch):K=k_;break
        o[c]=(e,st,cont,r,q,K)
    _G[t.name]=o;return o
def fine(e,K,v):
    """round values to the finer output grid"""
    if not K:return np.round(v,6)
    s=e.step/K;return np.round((e.origin+np.rint((v*1e6-e.origin)/s)*s)/1e6,6)
def snap3(t,ref,x,g,fit=None,seed=0):
    """rows of a smooth generator (3,6,7,8,9). fit: which simulator fit made the row"""
    x=x.copy();r=np.random.default_rng([seed,t.index,g]);fit=np.zeros(len(x),int) if fit is None else np.asarray(fit)
    for c,(e,st,cont,_,_,K) in grids3(t,ref).items():
        v=x[c].to_numpy(float).copy();d,res=e.decode(v)
        if not cont:
            if st==2:m=e.decode(t.x[c].to_numpy(float)[ref])[0].min();d=m+2*np.rint((d-m)/2)
            x[c]=np.round((e.origin+d*e.step)/1e6,6);continue
        full=max(.3,1-2.1/e.step) if e.step<20 else .9;u_,cn=np.unique(np.round(t.x[c].to_numpy(float)[ref],6),return_counts=True);atom=u_[cn>=.03*len(ref)]
        for u in np.unique(fit):
            i=np.flatnonzero(fit==u);on=res[i]<=.8;keep=np.isin(np.round(v[i],6),atom)
            for m in(v[i].min(),v[i].max()):
                z=v[i]==m
                if z.sum()>1:keep|=z
            free=on&~keep
            if (~on).sum()<.5*full*max(((~on)|free).sum(),1):v[i[free]]+=r.uniform(-.5,.5,free.sum())*e.step/1e6
            v[i]=np.where(keep,v[i],fine(e,K,v[i]))
        x[c]=np.round(v,6)
    return x
def g5one(t,ref_rows,ref_idx,rep,cols,SD=13,N2=900,NR=300):
    """the 900 SMOTE rows of half2.one for this half split, regenerated with the same random numbers; columns the generators do not round stay unrounded (then finer grid)"""
    from scratch.donorlink.half2 import halves_of,G5
    from scratch.donorlink.smv import hs,design,encode
    from sklearn.neighbors import NearestNeighbors
    _,B=halves_of(t.name,rep,len(ref_rows));H=ref_rows.iloc[B].reset_index(drop=True);c_=min(1.,len(H)/hs(t));r=np.random.default_rng([SD,t.index,rep]);[r.integers(1<<30) for _ in range(6)];r.integers(0,len(H),(2,N2));num,cat=list(t.num),list(t.cat);G=grids3(t,ref_idx);o=[]
    for v in G5:
        p=dict(k='5',lam='row',met='std',cat='mode');p.update(dict(a.split('=') for a in v.split(';') if a));k=max(5,round(int(p['k'])*c_));z,co=encode(H,num);n=NR
        if p['met']=='std':X=design(z,num,cat)
        else:a=z[num].to_numpy(float);X=np.hstack([(a-a.min(0))/np.where(np.ptp(a,0)>0,np.ptp(a,0),1)]+[pd.get_dummies(H[c]).to_numpy(float) for c in cat])
        a=r.integers(len(z),size=n);ix=NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X[a],return_distance=False);b=ix[np.arange(n),r.integers(1,k+1,size=n)];u=r.random(n);e_=float(p['lam'][3:]);u=r.random(n)*(1+2*e_)-e_;d={}
        for c in num:
            x=z[c].to_numpy(float);w=x[a]+u*(x[b]-x[a]);cont=c in G and G[c][2]
            if c in co:w=(np.rint(w) if not cont else w)*co[c][0]+co[c][1]
            if cont:w=np.where(x[a]==x[b],np.round(w,6),fine(G[c][0],G[c][5],w))
            d[c]=np.round(w,6)
        for c in cat:q=H[c].to_numpy();d[c]=np.where(r.random(n)<.5,q[a],q[b])
        o.append(pd.DataFrame(d)[cols])
    return pd.concat(o,ignore_index=True)
def g5free(t,ref_rows,ref_idx,rep,cols):
    """rows of the half-split set in use: half2 (default), half3 (second batch) or half23 (both, first batch first)"""
    import os
    S={'half2':[(13,900,300)],'half3':[(14,1800,600)],'half23':[(13,900,300),(14,1800,600)]}[os.environ.get('HALFDIR','half2')];return pd.concat([g5one(t,ref_rows,ref_idx,rep,cols,*q) for q in S],ignore_index=True)

def off3(t,ref,x):
    o={};L=np.zeros(len(x));m=0
    for c,(e,st,cont,r,q,K) in grids3(t,ref).items():
        if not cont or r>.17:continue
        z=e.decode(x[c].to_numpy(float))[1]>.8;p=(1-1/K if K else max(.3,1-2.1/e.step) if e.step<20 else .93)*.95;r_=max(r,.002);o[f'off_{c}']=z.astype(float);L+=np.where(z,np.log(p/r_),np.log((1-p)/(1-r_)));m+=1
    if not o:return pd.DataFrame(index=x.index)
    k=sorted(o,key=lambda c:-grids3(t,ref)[c[4:]][4]/(grids3(t,ref)[c[4:]][3]+.01))[:8];return pd.DataFrame({**{c:o[c] for c in k},'offsum':np.sum(list(o.values()),0),'offllr':np.clip(L,-15,30)},index=x.index)
def extra3(t,ref,x,A,skip=('cntlik','unseenpairs','fd')):
    return pd.concat([lawfeats(t,ref,x,skip=skip),relfeats(t,ref,x),off3(t,ref,x),lawx(t,ref,x),look(t,ref,A,x)],axis=1)
if __name__=='__main__':
    import sys
    from joblib import Parallel,delayed
    from src.data import TABLES
    def one(T):
        import warnings;warnings.filterwarnings('ignore')
        from src.data import read_table
        from src.split import split
        from scratch.donorlink.evx3 import grids3,g5free
        from scratch.donorlink.half2 import OUT as HALF
        t=read_table(T);s=split(t);sr=np.sort(s.ref);ref=t.x.iloc[sr].reset_index(drop=True);G=grids3(t,sr);h=pd.read_parquet(HALF/f'{T}_0.parquet');h=h[h['__g']==5].reset_index(drop=True);x=g5free(t,ref,sr,0,list(t.x.columns));same=[c for c in t.x.columns if (c not in G or not G[c][2])];ok=np.mean([(h[c].astype(str)==x[c].astype(str)).mean() if c in t.cat else np.isclose(h[c],x[c],atol=2e-6).mean() for c in same]);return T,round(float(ok),4),{c:(round(G[c][0].step,1),round(G[c][3],3),round(G[c][4],3),G[c][5],round(float((G[c][0].decode(h[c].to_numpy(float))[1]>.8).mean()),2),round(float((G[c][0].decode(x[c].to_numpy(float))[1]>.8).mean()),2)) for c in G if G[c][2]}
    for T,ok,d in Parallel(n_jobs=9)(delayed(one)(T) for T in TABLES):print(T,'G5 regenerated, equal cells in unchanged columns',ok,'| continuous columns (step, off reals, off test, K, off old G5, off new G5):',d)
