"""Copying generators in disjoint worlds (worlds.py): every fit uses a sample of the hidden sample's size from half B + the fold of confident test reals outside the context, and textbook parameters (no rescaling).
G1 rank noise (three settings), G2 two-block bootstrap, G4 single CART chain with leaf 20/25/30 in random column orders, G5 SMOTE with 5 (one setting: 8) neighbours (corrected 2026-12-23). Merged rare categories get virtual original levels for G4 and G5 (vlev.py).
Per split and fold NR rows of each generator. usage: REPOFF=.. half8.py OUT NR workers [tables] -> sim/OUT/<T>_<r>.parquet with __g, __k, __c"""
import sys,numpy as np,pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
R=Path('scratch/donorlink/sim')
def g5rows(t,H,ref_idx,cols,NR,r,rule,w,k=5):
    """SMOTE: standardised numbers + one-hot columns of weight w, partner = one of the k nearest rows, one interpolation weight per row; rule pick = category of either parent, column by column (fits the unlabelled G5 rows best: g5eval.py), mode = commonest category of the k neighbours. Values are rounded to the data grid (grids3), except in columns the generators leave unrounded."""
    from sklearn.neighbors import NearestNeighbors
    from scratch.donorlink.smv import design,encode
    from scratch.donorlink.evx3 import grids3,fine
    num,cat=list(t.num),list(t.cat);G=grids3(t,ref_idx);z,co=encode(H,num);D=[pd.get_dummies(H[c]).to_numpy(float)*(w if num else 1) for c in cat];X=np.hstack(([design(z,num,[])] if num else [])+D);a=r.integers(len(z),size=NR);ix=NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X[a],return_distance=False);ix=np.where(ix==a[:,None],-1,ix);nb=np.array([[q for q in row if q>=0][:k] for row in ix]);b=nb[np.arange(NR),r.integers(0,k,NR)];u=r.random(NR);d={}
    for c in num:
        x=z[c].to_numpy(float);v=x[a]+u*(x[b]-x[a]);cont=c in G and G[c][2]
        if c in co:v=(np.rint(v) if not cont else v)*co[c][0]+co[c][1]
        if cont:v=np.where(x[a]==x[b],np.round(v,6),fine(G[c][0],G[c][5],v))
        elif c in G:
            e,st=G[c][:2];q=e.decode(np.asarray(v,float))[0]
            if st==2:m=e.decode(t.x[c].to_numpy(float)[ref_idx])[0].min();q=m+2*np.rint((q-m)/2)
            v=(e.origin+q*e.step)/1e6
        d[c]=np.round(v,6)
    for c in cat:
        q=pd.factorize(H[c].astype(str),sort=True);L=np.asarray(q[1],object)
        if rule=='pick':d[c]=L[np.where(r.random(NR)<.5,q[0][a],q[0][b])]
        else:C=np.zeros((NR,len(L)));np.add.at(C,(np.repeat(np.arange(NR),k),q[0][nb].ravel()),1);d[c]=L[(C+r.random(C.shape)*.5).argmax(1)]
    return pd.DataFrame(d)[cols]
def one(a):
    n,rep,OUT,NR=a;f=R/OUT/f'{n}_{rep}.parquet'
    if f.exists():return n,rep
    from scratch.donorlink.worlds import base,sample,size
    from scratch.donorlink.mixgen import mix
    from scratch.donorlink.seq3 import gen
    from scratch.donorlink.half2 import ncard
    from scratch.donorlink.half4 import CF as C1
    from scratch.donorlink.vlev import sizes,apply as vapply,merge as vmerge
    import os
    t,A,B,E,Ef=base(n,rep);sr=np.sort(np.r_[A,B]);cols=list(t.x.columns);num,cat=list(t.num),list(t.cat);ref=t.x.iloc[sr];VS={c:sizes(ref[c]) for c in cat};hi=[q for q in cat if ncard(ref[q])>10];cut=__import__('scratch.donorlink.cuts',fromlist=['load']).load(n)[:len(cols)]>0;O=num+cat;sd=int(os.environ.get('REPOFF','0'));out=[];m0=size(n)
    def H_(c,q,virt):
        r=np.random.default_rng([sd,t.index,rep,c,q]);ix=sample(n,rep,c,m0,[sd,t.index,rep,c,q,1]);ix=np.unique(ix) if q//10==5 else ix;h=t.x.iloc[ix][cols].reset_index(drop=True)
        if virt:
            for x in cat:h[x]=vapply(h[x],VS[x],r)
        return h,r
    n3=NR//3
    for g in(1,2,4,5):
        for c in(0,1):
            for i in range(3):
                H,r=H_(c,10*g+i,g in(4,5))
                if g==1:x=mix(H,num,C1[i],n3,[sd,t.index,rep,c,i])[cols]
                elif g==2:a_,b_=r.integers(0,len(H),(2,n3));u,w=H.iloc[a_].reset_index(drop=True),H.iloc[b_].reset_index(drop=True);x=pd.DataFrame({q:(u if cut[O.index(q)] else w)[q] for q in cols})
                elif g==4:
                    X=H.copy();lv={}
                    for q in hi:lv[q]=np.array(sorted(H[q].unique()),object);X[q]=np.searchsorted(lv[q].astype(str),H[q].astype(str)).astype(float)
                    x=gen(X,num+hi,f'l={(20,25,30)[i]};o=rnd;enc=oh',n3,int(r.integers(1<<30)))
                    for q in hi:x[q]=lv[q][x[q].to_numpy(int)]
                    x=x[cols]
                else:x=g5rows(t,H,sr,cols,n3,r,*(('pick',1.,5),('pick',1.4,5),('pick',1.,8))[i])
                for q in cat:x[q]=vmerge(x[q])
                out.append(x.assign(__g=g,__k=i,__c=c))
    x=pd.concat(out,ignore_index=True)
    for c in num:x[c]=x[c].astype(float)
    x.to_parquet(f);return n,rep
if __name__=='__main__':
    from scratch.donorlink.worlds import ORDER
    OUT,NR,W=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);TT=sys.argv[4].split(',') if len(sys.argv)>4 else ORDER;(R/OUT).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(W) as ex:
        for i,a in enumerate(ex.map(one,[(n,r,OUT,NR) for n in TT for r in range(4)],chunksize=1)):print(i+1,*a,flush=True)
