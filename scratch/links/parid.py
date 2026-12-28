"""parents.py with the row positions in the table instead of positions among the query rows (all parents known). Real rows that the copy-type simulated rows were made from (G1: base row; G2: row of each block; G5: both SMOTE parents), recomputed with the seeds of half8.py. Reason: about 90 % of the test rows and all hold-out reals took part in the training samples of the simulators; their noisy copies, labelled synthetic, push the row itself towards synthetic (contam.py). Training with CLEAN=1 leaves out the copies of the rows a model has to score.
usage (environment of the batch: REPOFF AUG POOLSET HALFDIR): parents.py N tables [jobs] -> scratch/donorlink/vs/par/z<N>_<T>.npz with p0..p3 = rows x 2 in the row order of the training cache; value >= 0 position in split.query (test row or hold-out real), -2 visible real, -1 no known parent"""
import sys,os,numpy as np,pandas as pd
from pathlib import Path
from joblib import Parallel,delayed
O=Path('scratch/links/parid')
def g5par(t,H,r,w,k):
    from sklearn.neighbors import NearestNeighbors
    from scratch.donorlink.smv import design,encode
    num,cat=list(t.num),list(t.cat);z,co=encode(H,num);D=[pd.get_dummies(H[c]).to_numpy(float)*(w if num else 1) for c in cat];X=np.hstack(([design(z,num,[])] if num else [])+D);a=r.integers(len(z),size=NR3);ix=NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X[a],return_distance=False);ix=np.where(ix==a[:,None],-1,ix);nb=np.array([[q for q in row if q>=0][:k] for row in ix]);return a,nb[np.arange(NR3),r.integers(0,k,NR3)]
NR3=450
def one(n,N):
    from src.split import split
    from scratch.donorlink.worlds import base,sample,size
    from scratch.donorlink.vlev import sizes,apply as vapply
    f=O/f'z{N}_{n}.npz'
    if f.exists():return n,'done before'
    sd=int(os.environ['REPOFF']);m0=size(n);R={};chk=[]
    for rep in range(4):
        t,A,B,E,Ef=base(n,rep);sr=np.sort(np.r_[A,B]);cols=list(t.x.columns);num,cat=list(t.num),list(t.cat);VS={c:sizes(t.x.iloc[sr][c]) for c in cat};cut=__import__('scratch.donorlink.cuts',fromlist=['load']).load(n)[:len(cols)]>0;Oc=num+cat;q=split(t).query;inv=np.full(len(t.x),-2);inv[q]=np.arange(len(q));h=pd.read_parquet(f"scratch/donorlink/sim/{os.environ['HALFDIR']}/{n}_{rep}.parquet");P={g:[] for g in(1,2,5)}
        for g in(1,2,5):
            for c in(0,1):
                for i in range(3):
                    r=np.random.default_rng([sd,t.index,rep,c,10*g+i]);ix=sample(n,rep,c,m0,[sd,t.index,rep,c,10*g+i,1]);x=h[(h['__g']==g)&(h['__c']==c)&(h['__k']==i)];assert len(x)==NR3
                    if g==5:
                        ix=np.unique(ix);H=t.x.iloc[ix][cols].reset_index(drop=True)
                        for v in cat:H[v]=vapply(H[v],VS[v],r)
                        a,b=g5par(t,H,r,*((1.,5),(1.4,5),(1.,8))[i])
                    elif g==2:a,b=r.integers(0,len(ix),(2,NR3))
                    else:a=np.random.default_rng([sd,t.index,rep,c,i]).integers(0,len(ix),NR3);b=a
                    a,b=ix[a],ix[b];P[g].append(np.c_[a,b])
                    # checks against the stored rows
                    if g==2:chk.append(np.mean([(x[v].to_numpy()==t.x[v].to_numpy()[a if cut[Oc.index(v)] else b]).mean() for v in cols]))
                    elif num:
                        w=[]
                        for v in num:
                            s=np.sort(t.x[v].to_numpy(float));rk=lambda y:np.searchsorted(s,np.asarray(y,float))/len(s);u=rk(x[v]);ra,rb=rk(t.x[v].to_numpy()[a]),rk(t.x[v].to_numpy()[b]);w.append((np.abs(u-ra)<.16).mean() if g==1 else ((u>=np.minimum(ra,rb)-.02)&(u<=np.maximum(ra,rb)+.02)).mean())
                        chk.append(np.mean(w))
        g=np.load(f'scratch/donorlink/xc/z{N}8a/{n}_{rep}.npz',allow_pickle=True)['g'].astype(int);o=np.full((len(g),2),-1,'i4')
        for v in(1,2,5):o[g==v]=np.concatenate(P[v])
        R[f'p{rep}']=o
    chk=np.array(chk).reshape(4,3,6);np.savez_compressed(f,**R);x=np.concatenate([R[f'p{r}'] for r in range(4)]);k=(x!=-1).any(1);return n,'agreement G1 %.3f G2 %.3f G5 %.3f'%tuple(chk[:,j].mean() for j in range(3))+' | share with a test or hold-out parent %.2f'%(x[k]>=0).any(1).mean()
if __name__=='__main__':
    N,TB=sys.argv[1],sys.argv[2].split(',');O.mkdir(parents=True,exist_ok=True);assert os.environ['POOLSET']=='z'+N and os.environ['AUG']=='augz'+N
    for v in Parallel(n_jobs=int(sys.argv[3]) if len(sys.argv)>3 else 2,return_as='generator_unordered')(delayed(one)(n,N) for n in TB):print('z'+N,*v,flush=True)
