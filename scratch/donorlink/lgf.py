"""Detector trees whose leaves hold LINEAR models (LightGBM linear_tree, processor only): a third kind of detector next to the trees of xgf.py and the nets of mlpm.py. The real rows are few, and a linear model in each of seven leaves needs fewer of them than constant leaves (idea and first tests: ideas thread, scratch/ideas/lgd.py). Same rows, classes, weights and folds as the detector trees of xgf.py (NINE=0, FOLDS=4: every test row is scored only by trees that saw neither the row nor simulated copies of it); inputs = normal scores of 63 equally filled bins (edges from 30,000 simulated rows of the first batch, missing stays missing), because a linear model in a leaf needs comparable, bounded inputs.
usage: lgf.py TAG "z235;z239;.." T,T ROUNDS ; env as for xgf.py (PFU LKDIR SEEDS=0 FOLDS=4 NINE=0 NL=7 UW=.25 LSW DM LR CS SS L2 MCW RPT) and TH (6 threads), SIM (1 ; share of the simulated rows of every batch that is kept, drawn once per table and batch ; a number above 1 = about so many simulated rows over all batches), LL (1 = brake of the linear models), MDL (200 = smallest number of rows in a leaf)
Models: mdl/<TAG>/<T>_<seed>_<fold>.txt.gz, bin edges mdl/<TAG>/<T>_edges.npz, predictions scratch/g6hunt/pred/<TAG>/<T>.npz (P = views x rows x 10)"""
import sys,os,gc,time,warnings;warnings.filterwarnings('ignore')
import numpy as np,lightgbm as lgb
from pathlib import Path
from scipy.stats import norm
from src.data import TABLES,read_table
from src.split import split
from scratch.donorlink import xgf as F,savem as SM
TAG,SPEC,TB,NR=F.TAG,F.SPEC,F.TB,F.NR;E=F.E;TH,SIM,LL,MDL=E('TH',6),E('SIM',1.),E('LL',1.),E('MDL',200);assert not F.NINE and not F.CONT and not F.CWP,'detector only'
q63=np.arange(1,63)/63;tb=np.full(256,np.nan,'f4');tb[:63]=norm.ppf((np.arange(63)+.5)/63)
def edges(X):return [np.unique(np.quantile(v[np.isfinite(v)],q63)) if np.isfinite(v).any() else np.zeros(1,'f4') for v in X.T]
def bins(X,ed):
    o=np.empty(X.shape,'u1')
    for j,e in enumerate(ed):v=X[:,j].astype('f4');c=np.searchsorted(e,v,'right').astype('u1');c[~np.isfinite(v)]=255;o[:,j]=c
    return o
def params(sd,k,n):return dict(objective='multiclass',num_class=10,learning_rate=F.LR,num_leaves=F.NL,min_sum_hessian_in_leaf=F.MCW,min_data_in_leaf=MDL,feature_fraction=F.CS,bagging_fraction=min(F.SS,F.RPT/n),bagging_freq=1,lambda_l2=F.L2,max_bin=64,num_threads=TH,seed=sd*10+k,linear_tree=True,linear_lambda=LL,verbosity=-1,force_col_wise=True,deterministic=True)
def predict(b,x):return np.concatenate([np.log(b.predict(tb[x[i:i+20000]],num_threads=TH)+1e-7) for i in range(0,len(x),20000)])
def run(T):
    out=Path('scratch/g6hunt/pred')/TAG/f'{T}.npz'
    if out.exists():return 'done before'
    t0=time.time();D=[];ed=None;nb=sum(Path(f'scratch/donorlink/xc/{d}8a/{T}_0.npz').exists() for d in SPEC.split(';'))
    for d in SPEC.split(';'):
        v=F.load(d,T)
        if v is None:continue
        X,g,P,Q=v;del v
        if ed is None:ed=edges(X[np.random.default_rng(0).permutation(len(X))[:30000]].astype('f4'));sh=SIM if SIM<=1 else SIM/nb/len(X)
        if sh<1:j=np.flatnonzero(np.random.default_rng([int(T[1:]),int(d[1:]),79]).random(len(X))<sh);X,g,P=X[j],g[j],P[j]
        D.append((d,bins(X,ed),g,P,[bins(q,ed) for q in Q]));del X,Q;gc.collect()
    if not D:return 'no data'
    # rows, weights and folds exactly as in xgf.py
    i=list(TABLES).index(T);o=int(sum(len(split(read_table(q)).query) for q in TABLES[:i]));y=np.asarray(read_table(T).y)[split(read_table(T)).query];n=len(y);PO=np.load(f"scratch/donorlink/post10_{os.environ['PFU']}.npz")['PO'][o:o+n];Q=[v for d in D for v in d[4]];assert all(len(v)==n for v in Q)
    te=np.flatnonzero(y<=0);u0=np.where(y==0,1.,PO[:,0]);J=np.flatnonzero((y<=0)&(u0>.02));Y=np.concatenate([d[2] for d in D]+[np.zeros(len(J)*len(Q),int)]);A=np.concatenate([d[3] for d in D]);N0=len(A)
    WJ=np.concatenate([np.tile(np.where(np.isin(J,np.load(f'scratch/donorlink/aug{d[0]}.npz')[T+'_e']),F.LSW,F.UW*u0[J]) if F.LSW else F.UW*u0[J],4) for d in D]);X=np.concatenate([d[1] for d in D]+[q[J] for q in Q]);del D;gc.collect();nf=X.shape[1];QA=np.concatenate(Q);t1=time.time()
    S=np.zeros((len(Q),n,10));W=np.zeros(n);md=SM.D/TAG;md.mkdir(parents=True,exist_ok=True);np.savez_compressed(md/f'{T}_edges.npz',**{f'e{j}':e for j,e in enumerate(ed)})
    for sd in F.SEEDS:
        fo=np.full(n,-1);fo[te]=np.random.default_rng([sd,int(T[1:]),77]).permutation(len(te))%F.FO
        for k in range(F.FO):
            U=np.r_[1.-((A>=0)&(fo[np.maximum(A,0)]==k)).any(1),WJ*np.tile(fo[J]!=k,len(Q))];w=(1/np.bincount(Y,U,minlength=10))[Y]*U;w/=w.mean();u=np.flatnonzero(U>0);pa=params(sd,k,len(u));ds=lgb.Dataset(tb[X[u]],Y[u],weight=w[u],params=pa,free_raw_data=True).construct();gc.collect();b=lgb.train(pa,ds,NR);del ds;gc.collect();SM.tree(b,TAG,f'{T}_{sd}_{k}');m=(fo==k)|(fo<0);W+=m;S[:,m]+=predict(b,QA).reshape(len(Q),n,10)[:,m];print(T,'seed',sd,'fold',k,'rows',len(u),f'{time.time()-t0:.0f}s',flush=True);del b
    L=S/W[None,:,None];L-=np.logaddexp.reduce(L,2,keepdims=True);np.savez_compressed(out,P=np.exp(L).astype('f4'));return f'simulated rows {N0} real {len(Y)-N0} inputs {nf} views {len(Q)} {time.time()-t0:.0f}s (reading {t1-t0:.0f}s)'
if __name__=='__main__':
    (Path('scratch/g6hunt/pred')/TAG).mkdir(parents=True,exist_ok=True);SM.settings(TAG,data=SPEC,tables=TB,trees=NR,seeds=f'LightGBM seed = 10 x seed + fold, seeds {F.SEEDS}; test-row folds default_rng([seed, table number, 77]); rows kept default_rng([table number, batch number, 79])',par=dict(SIM=SIM,TH=TH,UW=F.UW,LSW=F.LSW,FOLDS=F.FO,LKDIR=str(F.LK),**params(0,0,1)));t0=time.time()
    for T in TB.split(','):print(T,run(T),f'total {time.time()-t0:.0f}s',flush=True)
