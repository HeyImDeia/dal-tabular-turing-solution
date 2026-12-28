"""Row builder of icga.py (same order: half A, query, half B, copying rows, pools) without the torch imports; adds ref = encoded reference reals."""
import os
from pathlib import Path
import numpy as np,pandas as pd
from src.data import read_table
from src.split import split
from scratch.donorlink.pools import frame
from scratch.donorlink.half2 import halves_of,ncard
HD=Path("scratch/donorlink/sim")/os.environ.get("HALFDIR","half6");SEL=os.environ.get("AUG","aug1")
def snapped(t,sr,f,g):
    """SNAP=1: values of the smooth generators on the output grid that the unlabelled synthetic rows use (evx3.snap3), as in evbuild.py"""
    if not os.environ.get('SNAP'):return f
    from scratch.donorlink.evx3 import snap3
    k=f['__k'].to_numpy();return snap3(t,sr,f,g,k)
def table(n,rep):
    t=read_table(n);s=split(t);cols=list(t.x.columns);num=list(t.num);sr=np.sort(s.ref);ref=t.x.iloc[sr][cols].reset_index(drop=True);ia,ib=halves_of(n,rep,len(ref));h=pd.read_parquet(HD/f'{n}_{rep}.parquet');P=[ref.iloc[ia],t.x.iloc[s.query][cols],ref.iloc[ib],h[cols]]+[snapped(t,sr,frame(n,g,cols,ref,num,rep=rep),g)[cols] for g in(3,6,7,8,9)];sz=np.cumsum([0]+[len(x) for x in P]);D=pd.concat(P,ignore_index=True);hi=[c for c in t.cat if ncard(ref[c])>10];isc=np.array([c in t.cat and c not in hi for c in cols]);nA=len(ia)
    cut=__import__('scratch.donorlink.cuts',fromlist=['load']).load(n)[:len(cols)]>0;Oc=list(t.num)+list(t.cat);side=np.array([cut[Oc.index(c)] for c in cols]);a=np.load(f'scratch/donorlink/{SEL}.npz');E=nA+a[n+'_e'];Ef=a[n+'_f'];rg=np.random.default_rng([rep,t.index,41]);fold=rg.integers(0,2,len(D));fold[E]=1-Ef;ok=np.ones(len(D),bool);ok[:nA]=False
    from scratch.donorlink.worlds import is_z,zfold
    if is_z():
        fold[sz[3]:sz[4]]=h['__c'].to_numpy()
        for i,g in enumerate((3,6,7,8,9)):fold[sz[4+i]:sz[5+i]]=zfold(n,g,rep)
    else:
        for i in range(4,9):ix=np.arange(sz[i],sz[i+1]);ok[ix]=(np.arange(len(ix))%2)==rep%2
        if os.environ.get('POOLALL'):ok[sz[4]:]=True
    lev={c:np.unique(D[c].astype(str)) for c in cols if c not in num};enc=lambda F:np.column_stack([F[c].to_numpy(float) if c in num else np.searchsorted(lev[c],F[c].astype(str)).astype(float) for c in cols]);return dict(t=t,D=D,M=enc(D),enc=enc,nA=nA,sz=sz,isc=isc,hi=hi,side=side,ok=ok,fold=fold,E=E,Ef=Ef,sr=sr,cols=cols,ref=enc(ref))
