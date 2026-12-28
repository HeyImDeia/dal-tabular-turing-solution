"""Half-split simulation of the row-copying generators. ref = A + B (random halves). G1, G2, G4, G5 are fitted on B only, so exact-value statistics can be taken against A, which they never saw,
just as the real generators never saw the visible reals. Leaf sizes shrink with |B|/|H| so trees keep the same number of leaves. usage: half.py [splits]  -> sim/half/<T>_<rep>.parquet with __g, __k and the split is reproducible via halves_of()"""
import sys;from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from pathlib import Path
import os
OUT=Path('scratch/donorlink/sim')/os.environ.get('HALFDIR','half2')
G1=['k=rf;l=20;mf=sk','k=rf;l=20;mf=sk;o=rnd','k=rf;l=20;mf=sk;o=rev'];G4=['l=30','l=30;o=rnd','l=30;o=rev'];G5=['k=50;cat=pick;met=mm;lam=ext0.2','k=25;cat=pick;met=mm;lam=ext0.2','k=40;cat=pick;met=std;lam=ext0.2']
def halves_of(n,rep,nref):
    """row positions (within ref) of A and B; reps 2j and 2j+1 are the two sides of one split; env REPOFF=4 shifts to new splits (second batch); FULLQ=1: A = all reference reals, only for scoring query rows (see augctx.py)"""
    if int(os.environ.get('REPOFF','0'))>=804:
        # quarter design (batches z200 and later): B = one quarter of the reference reals, A = the other three
        m=np.zeros(nref,bool);m[np.random.default_rng([907,int(n[1:]),int(os.environ['REPOFF'])//4,4]).permutation(nref)[rep::4]]=True;a,b=np.flatnonzero(~m),np.flatnonzero(m);return (np.arange(nref),b) if os.environ.get('FULLQ') else (a,b)
    rep=rep+int(os.environ.get('REPOFF','0'));p=np.random.default_rng([907,int(n[1:]),rep//2]).permutation(nref);h=nref//2;a,b=np.sort(p[:h]),np.sort(p[h:]);a,b=(a,b) if rep%2==0 else (b,a);return (np.arange(nref),b) if os.environ.get('FULLQ') else (a,b)
def ncard(v):r=float((v=='L_RARE').mean());return v.nunique()-(r>0)+(max(1,int(np.ceil(r/.005))) if r>0 else 0)
def one(a):
    n,rep=a;f=OUT/f'{n}_{rep}.parquet'
    if f.exists():return n
    from scratch.donorlink.seq3 import gen
    from scratch.donorlink.smv import sm,hs
    from src.data import read_table
    from src.split import split
    t=read_table(n);ref=t.x.iloc[np.sort(split(t).ref)].reset_index(drop=True);_,B=halves_of(n,rep,len(ref));H=ref.iloc[B].reset_index(drop=True);c=min(1.,len(H)/hs(t));cols=list(t.x.columns);o=[];hi=[q for q in t.cat if ncard(ref[q])>10];X=H.copy();lv={}
    for q in hi:lv[q]=np.array(sorted(H[q].unique()),object);X[q]=np.searchsorted(lv[q].astype(str),H[q].astype(str)).astype(float)
    r=np.random.default_rng([13,t.index,rep])
    for g,CF in((1,G1),(4,G4)):
        for k,v in enumerate(CF):
            l=int(v.split('l=')[1].split(';')[0]);v=v.replace(f'l={l}',f'l={max(3,round(l*c))}');x=gen(X,t.num+hi,v+';enc=oh',300,int(r.integers(1<<30)))
            for q in hi:x[q]=lv[q][x[q].to_numpy(int)]
            o.append(x[cols].assign(__g=g,__k=k))
    cut=np.load('scratch/challenge/cut1.npz')[n][:len(cols)]>0;O=list(t.num)+list(t.cat);i,j=r.integers(0,len(H),(2,900));u,w=H.iloc[i].reset_index(drop=True),H.iloc[j].reset_index(drop=True);o.append(pd.DataFrame({q:(u if cut[O.index(q)] else w)[q] for q in cols}).assign(__g=2,__k=0))
    for k,v in enumerate(G5):K=int(v.split('k=')[1].split(';')[0]);v=v.replace(f'k={K}',f'k={max(5,round(K*c))}');o.append(sm(v,H,t,300,r)[cols].assign(__g=5,__k=k))
    x=pd.concat(o,ignore_index=True)
    for q in t.cat:x[q]=x[q].astype(str)
    x.to_parquet(f);return n
if __name__=='__main__':
    from src.data import TABLES
    OUT.mkdir(parents=True,exist_ok=True);R=int(sys.argv[1]) if len(sys.argv)>1 else 4
    with ProcessPoolExecutor(10) as ex:print(len(list(ex.map(one,[(n,r) for r in range(R) for n in TABLES],chunksize=1))),'files')
