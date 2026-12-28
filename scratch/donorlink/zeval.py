"""Label-free test of training mixes for the trees: train on SPEC, predict the simulated rows of the disjoint-worlds splits 0,1 of cache TEST (other generator fits than any training row) and the hold-out reals under the same splits. Also stores the query predictions under those splits, so that labelled rows can be checked with labll.py.
usage: zeval.py TAG "CACHE[@splits][:classes];..." TESTCACHE tables rows_per_class trees n_jobs -> scratch/donorlink/zev/TAG/<T>.npz (L log probabilities, g, r; H hold-out reals) ; then the table of scores
only scores: zeval.py - TAG[,TAG] TESTCACHE tables"""
import sys,os,time,warnings;warnings.filterwarnings('ignore')
import numpy as np
from pathlib import Path
from joblib import Parallel,delayed
from scipy.stats import rankdata
XC=Path('scratch/donorlink/xc');OD=Path('scratch/donorlink/zev');LR,NL=float(os.environ.get('LR','.05')),int(os.environ.get('NL','15'))
def fitgb(X,Y,w,nt,seed,nj=2):
    """ten-class boosted trees; LIB=lgb (processor) or xgb (graphics card), same settings in both; returns a function giving class probabilities"""
    if os.environ.get('LIB','lgb')=='lgb':
        import lightgbm as lgb;c=lgb.LGBMClassifier(n_estimators=nt,learning_rate=LR,num_leaves=NL,min_child_samples=20,colsample_bytree=float(os.environ.get("CS",".35")),max_bin=int(os.environ.get("MB","255")),subsample=.7,subsample_freq=1,reg_lambda=5,verbose=-1,n_jobs=nj,random_state=seed).fit(X,Y,sample_weight=w);return c.predict_proba
    import xgboost as xgb;d=xgb.QuantileDMatrix(X,Y,weight=w,max_bin=int(os.environ.get('MB','128')));p=dict(objective='multi:softprob',num_class=10,tree_method='hist',device='cuda',grow_policy='lossguide',max_depth=0,max_leaves=NL,learning_rate=LR,colsample_bytree=.35,subsample=.7,reg_lambda=float(os.environ.get('RL','2')),min_child_weight=float(os.environ.get('MCW','3')),max_bin=int(os.environ.get('MB','128')),seed=seed,verbosity=0);b=xgb.train(p,d,nt);return lambda Z:b.inplace_predict(Z)
def feat(a,k):
    """rows k of a cache file; NORAW=1 leaves out the table's own columns and keeps only evidence"""
    v=a['V'][0][k].astype('f4');return v[:,v.shape[1]-int(a['nx'])-18:] if os.environ.get('NORAW') else v
def pseudo(T,hold=False):
    """rows of the query block used as further reals and their weights: unlabelled test rows by PSEUDO (soft = probability of being real under fusion PFU); hold=True adds the hold-out reals with weight 1 (final models only, scored out of fold)"""
    from src.data import TABLES,read_table
    from src.split import split
    i=list(TABLES).index(T);t=read_table(T);y=np.asarray(t.y)[split(t).query];o=int(sum(len(split(read_table(q)).query) for q in TABLES[:i]));p=np.load(f"scratch/donorlink/post10_{os.environ.get('PFU','e14')}.npz")['PO'][o:o+len(y),0];e=os.environ['PSEUDO'];j=np.flatnonzero((y<0)&(p>(.02 if e=='soft' else float(e))));u=p[j] if e=='soft' else np.ones(len(j));h=np.flatnonzero(y==0) if hold else np.array([],int);return np.r_[j,h],np.r_[u,np.ones(len(h))]
def run(T,tag,spec,test,m,nt):
    import warnings;warnings.filterwarnings('ignore')
    from src.data import read_table
    from src.split import split
    f=OD/tag/f'{T}.npz'
    if f.exists():return T,0,0
    t0=time.time();X,Y,U=[],[],[]
    for s in spec.split(';'):
        c_,_,cl=s.partition(':');c_,_,rr=c_.partition('@');cl=[int(v) for v in cl.split(',')] if cl else list(range(10))
        for r in ([int(v) for v in rr.split(',')] if rr else range(4)):
            a=np.load(XC/c_/f'{T}_{r}.npz',allow_pickle=True);g=a['g'];w=np.isin(g,cl);
            if os.environ.get('SUB'):
                # half of the rows of every generator: SUB=rows keeps all copies with half their rows, SUB=copies keeps half of the copies with all their rows (copying generators: half of the rows in both)
                kk=a['k'];q_=np.random.default_rng([r,int(T[1:]),sum(map(ord,c_))])
                for g_ in range(1,10):
                    if g_ in (3,6,7,8,9):
                        ks=np.unique(kk[g==g_])
                        if os.environ['SUB']=='copies':w&=~((g==g_)&np.isin(kk,q_.permutation(ks)[len(ks)//2:]))
                        else:
                            for u_ in ks:j_=np.flatnonzero((g==g_)&(kk==u_));w[q_.permutation(j_)[len(j_)//2:]]=False
                    else:j_=np.flatnonzero(g==g_);w[q_.permutation(j_)[len(j_)//2:]]=False
            X.append(feat(a,w));Y.append(g[w]);U.append(np.ones(w.sum()))
            # test rows as further reals: all with their probability of being real as weight (PSEUDO=soft) or the nearly certain ones (PSEUDO=.95)
            if os.environ.get('PSEUDO'):j,u=pseudo(T);q=np.flatnonzero(g==99)[j];X.append(feat(a,q));Y.append(np.zeros(len(q),int));U.append(u)
    X,Y,U=np.concatenate(X),np.concatenate(Y),np.concatenate(U);rg=np.random.default_rng([5,int(T[1:])]);I=np.concatenate([rg.permutation(np.flatnonzero(Y==c))[:m] for c in range(10)]);w=(1/np.bincount(Y[I],U[I],minlength=10))[Y[I]]*U[I];w=w/w.mean();pp=fitgb(X[I],Y[I],w,nt,0);t=read_table(T);y=np.asarray(t.y)[split(t).query];L,G,R,Q=[],[],[],[]
    for r in(0,1):a=np.load(XC/test/f'{T}_{r}.npz',allow_pickle=True);g=a['g'];V=feat(a,slice(None));k=(g>0)&(g<99);L.append(pp(V[k]));G.append(g[k]);R.append(np.full(k.sum(),r));Q.append(pp(V[g==99]))
    Q=np.stack(Q).astype('f4');f.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,L=np.log(np.concatenate(L)+1e-7).astype('f4'),g=np.concatenate(G),r=np.concatenate(R),H=np.log(Q[:,y==0]+1e-7),P=Q);p=Path('scratch/g6hunt/pred')/('zev_'+tag);p.mkdir(exist_ok=True);np.savez_compressed(p/f'{T}.npz',P=Q);return T,len(I),time.time()-t0
au=lambda p,n:(rankdata(np.r_[p,n])[:len(p)].sum()-len(p)*(len(p)+1)/2)/len(p)/len(n)
def score(tag,TB):
    S=[]
    for T in TB:
        z=np.load(OD/tag/f'{T}.npz');L=z['L'].astype(float);g=z['g'];A=L[:,1:]-np.logaddexp.reduce(L[:,1:],1,keepdims=True);d=lambda L:np.logaddexp.reduce(L[...,1:],-1)-L[...,0];H=d(z['H'].astype(float))
        for c in range(1,10):
            m=g==c;v=A[:,c-1]-np.log(np.maximum(1-np.exp(A[:,c-1]),1e-9));S.append((int(T[1:]),c,-A[m,c-1].mean(),au(v[m],v[~m]),np.mean([au(d(L[m&(z['r']==r)]),H[r]) for r in(0,1)])))
    return np.array(S)
if __name__=='__main__':
    tag,spec,test,tb=sys.argv[1:5];TB=tb.split(',')
    if tag!='-':
        m,nt,nj=map(int,sys.argv[5:8]);t0=time.time()
        for T,n,s in Parallel(n_jobs=nj,return_as='generator_unordered')(delayed(run)(T,tag,spec,test,m,nt) for T in TB):print(T,'rows',n,f'{s:.0f}s total {time.time()-t0:.0f}s',flush=True)
        TG=[tag]
    else:TG=spec.split(',')
    B=None;print('%-10s'%'tag','attr loss  attr AUC   det AUC (hold-out reals) | attribution loss G1..G9 | detection loss x1e3 G1..G9')
    for q in TG:
        S=score(q,TB);f=lambda c,i:S[S[:,1]==c,i].mean();print('%-10s'%q,f'{S[:,2].mean():.4f}   {S[:,3].mean():.5f}   {S[:,4].mean():.5f} |',' '.join(f'{f(c,2):.3f}' for c in range(1,10)),'|',' '.join(f'{1e3*(1-f(c,4)):5.1f}' for c in range(1,10)))
        if B is None:B=S
        else:
            dl=(S-B)[:,2:];t=np.array([dl[S[:,0]==u].mean(0) for u in np.unique(S[:,0])]);print('   minus first: loss %+.4f (se %.4f) attr AUC %+.5f (se %.5f) det AUC %+.5f (se %.5f)'%tuple(np.column_stack([t.mean(0),t.std(0)/np.sqrt(len(t))]).ravel()))
