"""Corrected G5 rows: SMOTE with 5 nearest neighbours (standardised numeric columns, one-hot categories with weight .5 as in SMOTE-NC), one uniform weight per row; categories = most frequent one among the neighbours (ties at random), a third of the rows with a category from either parent.
Numeric output follows the rounding rule of evx3 (columns that the generators do not round stay unrounded or on the finer grid), so evbuild takes these rows from the file (env G5FILE=1).
Copies a half4/half5 file and replaces its G5 rows (same positions). usage: half6.py half4 half6 | half6.py half5 half7"""
import sys,numpy as np,pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
R=Path('scratch/donorlink/sim');CF=[('mode',.5),('mode',1.),('pick',.5)]
def g5rows(t,ref_rows,ref_idx,rep,cols,NR,seed):
    from sklearn.neighbors import NearestNeighbors
    from scratch.donorlink.half2 import halves_of
    from scratch.donorlink.smv import hs,design,encode
    from scratch.donorlink.evx3 import grids3,fine
    _,B=halves_of(t.name,rep,len(ref_rows));H=ref_rows.iloc[B].reset_index(drop=True);c_=min(1.,len(H)/hs(t));k=max(3,round(5*c_));num,cat=list(t.num),list(t.cat);G=grids3(t,ref_idx);o=[];z,co=encode(H,num)
    for i,(rule,w) in enumerate(CF):
        r=np.random.default_rng([seed,t.index,rep,i]);X=np.hstack([design(z,num,[])]+[pd.get_dummies(H[c]).to_numpy(float)*w for c in cat]) if num else np.hstack([pd.get_dummies(H[c]).to_numpy(float) for c in cat]);a=r.integers(len(z),size=NR);ix=NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X[a],return_distance=False);ix=np.where(ix==a[:,None],-1,ix);nb=np.array([[q for q in row if q>=0][:k] for row in ix]);b=nb[np.arange(NR),r.integers(0,k,NR)];u=r.random(NR);d={}
        for c in num:
            x=z[c].to_numpy(float);v=x[a]+u*(x[b]-x[a]);cont=c in G and G[c][2]
            if c in co:v=(np.rint(v) if not cont else v)*co[c][0]+co[c][1]
            if cont:v=np.where(x[a]==x[b],np.round(v,6),fine(G[c][0],G[c][5],v))
            d[c]=np.round(v,6)
        for c in cat:
            q=pd.factorize(H[c].astype(str),sort=True);L=q[1].to_numpy() if hasattr(q[1],'to_numpy') else np.array(q[1],object)
            if rule=='pick':d[c]=L[np.where(r.random(NR)<.5,q[0][a],q[0][b])]
            else:
                C=np.zeros((NR,len(L)));np.add.at(C,(np.repeat(np.arange(NR),k),q[0][nb].ravel()),1);d[c]=L[(C+r.random(C.shape)*.5).argmax(1)]
        o.append(pd.DataFrame(d)[cols].assign(__g=5,__k=i))
    return pd.concat(o,ignore_index=True)
def one(a):
    src,dst,n,rep=a;f=R/dst/f'{n}_{rep}.parquet'
    if f.exists():return n
    from src.data import read_table
    from src.split import split
    t=read_table(n);cols=list(t.x.columns);sr=np.sort(split(t).ref);ref=t.x.iloc[sr][cols].reset_index(drop=True);h=pd.read_parquet(R/src/f'{n}_{rep}.parquet');m=(h.__g==5).to_numpy();k=int(m.sum());assert m[-k:].all() and k%3==0
    x=g5rows(t,ref,sr,rep,cols,k//3,51 if src=='half4' else 53);o=pd.concat([h.iloc[:-k],x[h.columns]],ignore_index=True)
    for c in h.columns:o[c]=o[c].astype(h[c].dtype)
    o.to_parquet(f);return n
if __name__=='__main__':
    from src.data import TABLES
    src,dst=sys.argv[1:3];(R/dst).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(10) as ex:print(len(list(ex.map(one,[(src,dst,n,r) for r in range(4) for n in TABLES],chunksize=2))),'files')
