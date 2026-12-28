"""What does twice the number of simulated worlds buy on each table? Trees (settings of gbt6.py, no test rows) trained on half a batch, one batch and, where given, several batches, all tested on the simulated rows of another batch; AUCs of the final form with the generator shares of a composition.
usage: slopeb.py COMPOSITION TESTCACHE "A@01;A;A,B,C,D" tables rounds jobs"""
import sys,os,time,warnings;warnings.filterwarnings('ignore')
import numpy as np
from pathlib import Path
from joblib import Parallel,delayed
def load(c,T,rs=(0,1,2,3)):
    X,Y=[],[]
    for r in rs:
        p=Path(f'scratch/donorlink/xc/{c}/{T}_{r}.npz')
        if p.exists():a=np.load(p,allow_pickle=True);g=a['g'];m=g<99;X.append(a['V'][0][m].astype('f4'));Y.append(g[m])
    return (np.concatenate(X),np.concatenate(Y)) if X else (None,None)
def wauc(p,wp,n,wn):
    s=np.r_[p,n];w1=np.r_[wp,np.zeros(len(n))];w0=np.r_[np.zeros(len(p)),wn];u,i=np.unique(s,return_inverse=True);a=np.bincount(i,w1,len(u));c=np.bincount(i,w0,len(u));return (a*(np.cumsum(c)-c/2)).sum()/max(a.sum()*c.sum(),1e-12)
def aucs(L,Y,c):
    from scipy.special import logsumexp
    pr=np.flatnonzero(c>=.004)+1;n=np.bincount(Y,minlength=10);cw=.9*c+.1/9;A,D=[],[];N=logsumexp(L[:,pr],1)-L[:,0]
    for g in pr:
        o=np.array([h for h in range(1,10) if h!=g]);s=L[:,g]-logsumexp(L[:,o]+np.log(cw[o-1]),1);p=Y==g;q=(Y>0)&~p&np.isin(Y,pr);A.append(wauc(s[p],np.ones(p.sum()),s[q],c[Y[q]-1]/n[Y[q]]));q=Y==0;D.append(wauc(N[p],np.ones(p.sum()),N[q],np.ones(q.sum())))
    return pr,np.array(A),np.array(D)
def run(T,CO,TE,specs,nt):
    import lightgbm as lgb,warnings;warnings.filterwarnings('ignore')
    from src.data import TABLES
    c=np.load(f'scratch/donorlink/post10_{CO}.npz')['C'][list(TABLES).index(T)];c=c[-9:]/c[-9:].sum();Xt,Yt=load(TE,T);o=[]
    for s in specs:
        X,Y=[],[]
        for q in s.split(','):
            b,_,h=q.partition('@');x,y=load(b,T,[int(i) for i in h] if h else (0,1,2,3))
            if x is None:break
            X.append(x);Y.append(y)
        else:
            X=np.concatenate(X);Y=np.concatenate(Y);w=(1/np.bincount(Y,minlength=10))[Y];t0=time.time();m=lgb.LGBMClassifier(n_estimators=nt,learning_rate=.05,num_leaves=7,min_child_samples=20,colsample_bytree=.06,max_bin=63,subsample=.7,subsample_freq=1,reg_lambda=5,verbose=-1,n_jobs=2,random_state=0).fit(X,Y,sample_weight=w/w.mean());L=np.log(m.predict_proba(Xt)+1e-7);o.append((s,len(Y),*aucs(L,Yt,c),time.time()-t0))
    return T,o
if __name__=='__main__':
    CO,TE,SP,tb,nt,nj=sys.argv[1:7];from src.data import TABLES;TB=list(TABLES) if tb=='all' else tb.split(',');t0=time.time()
    for T,o in Parallel(n_jobs=int(nj),return_as='generator_unordered')(delayed(run)(T,CO,TE,SP.split(';'),int(nt)) for T in TB):
        print(T,'present',len(o[0][2]),'|',' | '.join(f'rows {n} A {A.mean():.4f} D {D.mean():.4f}' for s,n,pr,A,D,_ in o),f'({time.time()-t0:.0f}s)',flush=True)
        np.savez(f'scratch/donorlink/vs/slope_{TE}_{T}.npz',**{f'{k}_{i}':v for i,(s,n,pr,A,D,_) in enumerate(o) for k,v in (('s',s),('pr',pr),('A',A),('D',D))})
