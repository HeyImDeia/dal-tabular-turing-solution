"""evadd.py for the evidence with the enlarged reference (icda.py, pcda.py): rows that were not scored are dropped from the cache; columns are chosen by the ranking of the old evidence (folders with suffix ICOLD) so that the columns are the same as in the old cache.
usage: evadda.py BASECACHE NEWCACHE tables|all jobs reps(comma) ; env ICK=K1,K2,K3, SRCA=f:ia,p:pra (prefix of the in-context folders, folder of the forests), KEEPOLD=1 also writes the same rows with the old evidence to <NEW>0"""
import sys,os,time,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from pathlib import Path
from joblib import Parallel,delayed
ROOT=Path('scratch/donorlink/xc');CP=(1,2,4,5)
def order(sz,hg):return np.concatenate([np.arange(sz[1],sz[2])]+[sz[2]+np.flatnonzero(hg==c) for c in CP]+[np.arange(sz[3+i],sz[4+i]) for i in range(5)]+[np.arange(sz[0],sz[1])])
def make(T,old,new,reps):
    import warnings;warnings.filterwarnings('ignore')
    from sklearn.preprocessing import PowerTransformer
    from src.data import read_table
    from scratch.donorlink.icfeat import icfeat,ranks
    HD=Path('scratch/donorlink/sim')/os.environ.get('HALFDIR','half6');t=read_table(T);S=os.environ.get('ICOLD','n');so=dict(full='if1'+S,own='io1'+S,seq='',oth='ix1'+S,rf='pr1'+S);A=dict(x.split(':') for x in os.environ.get('SRCA','f:ia,p:pra').split(','));sn=dict(full=A['f']+'f',own=A['f']+'o',seq='',oth=A['f']+'x',rf=A['p']);rk=ranks(T,range(4),so)
    for src,out in ([(sn,new)]+([(so,new+'0')] if os.environ.get('KEEPOLD') else [])):
        F={r:icfeat(T,r,src,groups='abcef',rk=rk) for r in reps};O={r:icfeat(T,r,so,groups='abcef',rk=rk)[0].columns for r in range(4)};keep=[c for c in O[0] if all(c in O[r] for r in range(4))]
        for r in reps:
            p=ROOT/out/f'{T}_{r}.npz'
            if p.exists():continue
            D,sz=F[r];a=np.load(ROOT/old/f'{T}_{r}.npz',allow_pickle=True);g=a['g'];hg=pd.read_parquet(HD/f'{T}_{r}.parquet')['__g'].to_numpy();od=order(sz,hg);ok=np.load(f'scratch/donorlink/dens/{sn["full"]}/{T}_{r}.npz')['ok'][od];X=D.reindex(columns=keep,fill_value=0).to_numpy(float)[od];assert len(X)==len(g);X,g,k=X[ok],g[ok],a['k'][ok];rg=np.random.default_rng([t.index,r]);w=np.concatenate([(lambda i:rg.choice(i,min(400,len(i)),replace=False))(np.flatnonzero(g==q)) for q in range(10)]);mu,sd=X[w].mean(0),X[w].std(0)+1e-9;Z=np.clip((X-mu)/sd,-60,60);lo,hi=Z[w].min(0),Z[w].max(0);pt=PowerTransformer().fit(Z[w]);Y=np.clip(np.nan_to_num(pt.transform(np.clip(Z,lo,hi))),-60,60);V=a['V'][:,ok];np.savez(p,V=np.stack([np.concatenate([V[v],(Z if v%2==0 else Y).astype('f2')],1) for v in range(4)]),g=g,k=k,nx=int(a['nx'])+len(keep),names=np.r_[a['names'],np.array(keep)])
    return T,len(keep)
if __name__=='__main__':
    from src.data import TABLES
    old,new,tb=sys.argv[1:4];nj=int(sys.argv[4]);reps=[int(v) for v in sys.argv[5].split(',')];[(ROOT/(new+s)).mkdir(parents=True,exist_ok=True) for s in(('','0') if os.environ.get('KEEPOLD') else ('',))];t0=time.time()
    for T,k in Parallel(n_jobs=nj,return_as='generator_unordered')(delayed(make)(T,old,new,reps) for T in (TABLES if tb=='all' else tb.split(','))):print(T,k,f'{time.time()-t0:.0f}s',flush=True)
