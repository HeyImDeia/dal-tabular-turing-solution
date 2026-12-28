"""Copy-classifier log-ratios for the exponential tilt, real data: out-of-fold for the simulated rows, fold average for the query rows. usage: qt.py CACHE OUT raw|all [jobs]  -> scratch/donorlink/qt/<OUT>/<T>_<g>.npz (A, B, pi, ks)"""
import sys,warnings;warnings.filterwarnings('ignore')
import numpy as np
from pathlib import Path
from joblib import Parallel,delayed
from scratch.donorlink.g8ok import keep
SM=(3,6,7,8,9)
def run(T,g,C,OUT,mode):
    import lightgbm as lgb,warnings;warnings.filterwarnings('ignore');from scratch.donorlink import savem as SV
    f=Path('scratch/donorlink/qt')/OUT/f'{T}_{g}.npz'
    if f.exists():return
    Z=[np.load(f'scratch/donorlink/xc/{C}/{T}_{r}.npz',allow_pickle=True) for r in range(4)];nx=int(Z[0]['nx']);M=[(a['g']==g)&keep(C,T,a['g'],a['k']) for a in Z];X=np.concatenate([a['V'][0][m] for a,m in zip(Z,M)]).astype('f4');k=np.concatenate([a['k'][m] for a,m in zip(Z,M)]);q=[a['V'][0][a['g']==99].astype('f4') for a in Z]
    if mode=='raw':X=X[:,:nx];q=[q[0][:,:nx]]
    ks,c=np.unique(k,return_inverse=True);pi=np.bincount(c)/len(c)
    if len(ks)<2:np.savez_compressed(f,A=np.zeros((1,0)),B=np.zeros((len(q[0]),0)),pi=pi,ks=ks);return
    r=np.random.default_rng([int(T[1:]),g]);A=np.zeros((len(c),len(ks)));B=np.zeros((len(q[0]),len(ks)));NF=2
    for sd in range(2):
        fo=r.integers(0,NF,len(c))
        for h in range(NF):
            m=lgb.LGBMClassifier(n_estimators=40,learning_rate=.07,num_leaves=8,min_child_samples=15,colsample_bytree=.5 if mode=='raw' else .3,subsample=.7,subsample_freq=1,reg_lambda=10,verbose=-1,n_jobs=1,random_state=10*sd+h).fit(X[fo!=h],c[fo!=h]);SV.tree(m,'qt_'+OUT,f'{T}_{g}_{sd}_{h}');j=m.classes_;A[np.ix_(fo==h,j)]+=np.log(m.predict_proba(X[fo==h])+1e-4)/2
            for v in q:B[:,j]+=np.log(m.predict_proba(v)+1e-4)/2/NF/len(q)
    np.savez_compressed(f,A=(A-np.log(pi)).astype('f4'),B=(B-np.log(pi)).astype('f4'),pi=pi,ks=ks)
if __name__=='__main__':
    from src.data import TABLES
    C,OUT,mode=sys.argv[1:4];from scratch.donorlink import savem as SV;SV.settings('qt_'+OUT,cache=C,mode=mode,seeds='folds rng [table, generator], random_state 10*sd+h');nj=int(sys.argv[4]) if len(sys.argv)>4 else 13;(Path('scratch/donorlink/qt')/OUT).mkdir(parents=True,exist_ok=True);Parallel(n_jobs=nj)(delayed(run)(T,g,C,OUT,mode) for g in (8,3,6,9,7) for T in TABLES if Path(f'scratch/donorlink/xc/{C}/{T}_0.npz').exists());print(len(list((Path('scratch/donorlink/qt')/OUT).glob('*.npz'))),'files')
