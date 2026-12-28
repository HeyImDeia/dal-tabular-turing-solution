"""Keep the K most useful columns of a cache per table: ranked by the split gain of a boosted-tree ten-class model fitted on simulated rows and half-B reals of all four half splits (no labelled, no test rows). Same columns for all splits and views; order kept.
usage: colsel.py OLD NEW K n_jobs [tables]"""
import sys,time,warnings;warnings.filterwarnings('ignore')
import numpy as np
from pathlib import Path
from joblib import Parallel,delayed
ROOT=Path('scratch/donorlink/xc')
def run(T,old,new,K):
    import lightgbm as lgb,warnings;warnings.filterwarnings('ignore')
    if all((ROOT/new/f'{T}_{r}.npz').exists() for r in range(4)):return T,0,[]
    A=[dict(np.load(ROOT/old/f'{T}_{r}.npz',allow_pickle=True)) for r in range(4)];X=np.concatenate([a['V'][0][a['g']<99] for a in A]).astype('f4');Y=np.concatenate([a['g'][a['g']<99] for a in A]);rg=np.random.default_rng([5,int(T[1:])]);I=np.concatenate([rg.permutation(np.flatnonzero(Y==c))[:2500] for c in range(10)]);w=(1/np.bincount(Y[I],minlength=10))[Y[I]];m=lgb.LGBMClassifier(n_estimators=200,learning_rate=.06,num_leaves=15,min_child_samples=20,colsample_bytree=.35,subsample=.7,subsample_freq=1,reg_lambda=5,verbose=-1,n_jobs=2,random_state=0,importance_type='gain').fit(X[I],Y[I],sample_weight=w/w.mean());g=m.feature_importances_;n=X.shape[1];nx=int(A[0]['nx']);sel=np.sort(np.argsort(-g)[:K])
    for r,a in enumerate(A):np.savez(ROOT/new/f'{T}_{r}.npz',V=a['V'][:,:,sel],g=a['g'],k=a['k'],nx=int((sel>=n-nx).sum()),names=a['names'][sel[sel>=n-nx]-(n-nx)],sel=sel)
    return T,g[sel].sum()/g.sum(),[int((sel<n-nx).sum()),n-nx,int((sel>=n-nx).sum()),nx]
if __name__=='__main__':
    from src.data import TABLES
    old,new,K,nj=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);TB=sys.argv[5].split(',') if len(sys.argv)>5 else list(TABLES);(ROOT/new).mkdir(parents=True,exist_ok=True);t0=time.time()
    for T,s,c in Parallel(n_jobs=nj,return_as='generator_unordered')(delayed(run)(T,old,new,K) for T in TB):print(T,'share of gain kept %.3f'%s,'kept/of base, kept/of evidence',c,f'{time.time()-t0:.0f}s',flush=True)
