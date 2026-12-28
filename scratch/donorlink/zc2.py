"""Composition of the test rows without self-training. Ten-class trees (no test rows in training) are trained on one batch and score the other batch; visible reals (half-B rows and hold-outs) are scored by models that did not see them (folds over real rows). Moment equation: mean posterior vector of the test rows = share_0 * mean over visible reals + sum share_g * mean over simulated rows of g; solved by weighted least squares, with standard errors from the finite numbers of test rows and visible reals.
usage: comp2.py BATCH_A:REPOFF,BATCH_B:REPOFF tables trees jobs [folds] -> prints expected rows per generator with s.e.; saves vs/comp2_<T>.npz"""
import sys,os,time,warnings;warnings.filterwarnings('ignore')
import numpy as np
from pathlib import Path
from joblib import Parallel,delayed
from scipy.optimize import nnls
XC='scratch/donorlink/xc/'
def halves(T,nref,ro):
    from scratch.donorlink.half2 import halves_of
    os.environ['REPOFF']=str(ro);o=[halves_of(T,r,nref)[1] for r in range(4)];os.environ.pop('REPOFF');return o
def one(T,spec,nt,K):
    import lightgbm as lgb,warnings;warnings.filterwarnings('ignore')
    from scratch.donorlink import savem as SM
    from src.data import read_table
    from src.split import split
    t=read_table(T);s=split(t);y=np.asarray(t.y)[s.query];nr=len(s.ref);n=len(y);B=[]
    for c in spec:
        c,ro=c.split(':');ro=int(ro);h=halves(T,nr,ro);V,G,R,I=[],[],[],[]
        for r in range(4):
            a=np.load(f'{XC}{c}/{T}_{r}.npz',allow_pickle=True);g=a['g'].astype(int);i=np.full(len(g),-1);assert (g==0).sum()==len(h[r]),(T,c,r,(g==0).sum(),len(h[r]));i[g==0]=h[r];i[g==99]=nr+np.arange(n);V.append(a['V'][0].astype('f4'));G.append(g);R.append(np.full(len(g),r));I.append(i)
        B.append([np.concatenate(v) for v in (V,G,R,I)])
    fo=np.random.default_rng([3,int(T[1:])]).permutation(nr+n)%K;hold=nr+np.flatnonzero(y==0);Ft=np.zeros((n,10));nT=0;Fr=np.zeros((nr+n,10));nR=np.zeros(nr+n);Sm=np.zeros((9,10));Sv=np.zeros((9,10,10));nS=0;ALL=[]
    for a in range(len(B)):
        X,G,R,I=B[a];Vt,Gt,Rt,It=B[(a+1)%len(B)]
        for k in range(K):
            isr=(G==0)|np.isin(I,hold);m=((G>0)&(G<99))|(isr&(fo[np.maximum(I,0)]!=k));Y=np.where(isr,0,G)[m];w=(1/np.bincount(Y,minlength=10))[Y];c=lgb.LGBMClassifier(n_estimators=nt,learning_rate=.05,num_leaves=7,min_child_samples=20,colsample_bytree=.06,max_bin=63,subsample=.7,subsample_freq=1,reg_lambda=5,verbose=-1,n_jobs=2,random_state=k).fit(X[m],Y,sample_weight=w/w.mean());SM.tree(c,'cmp_'+os.environ.get('C2','comp2').replace('/','_'),f'{T}_{a}_{k}')
            P=c.predict_proba(Vt)
            for r in range(4):
                q=(Rt==r)&(Gt==99);Ft+=P[q];nT+=1
                for g in range(1,10):e=P[(Rt==r)&(Gt==g)];Sm[g-1]+=e.mean(0)
                nS+=1
            z=((Gt==0)|np.isin(It,hold))&(fo[np.maximum(It,0)]==k);np.add.at(Fr,It[z],P[z]);np.add.at(nR,It[z],1)
    Ft/=nT;Sm/=nS;ok=nR>0;Fr=Fr[ok]/nR[ok,None];te=y<0;Fe=Ft[te];m0=Fr.mean(0);mt=Fe.mean(0);nt_=te.sum();pi=None
    # unknown shares of the nine generators; share_0 = 1 - sum
    A=(Sm-m0).T[1:];d=(mt-m0)[1:];p0=.78
    for it in range(3):
        S=np.cov(Fe[:,1:].T)/nt_+p0**2*np.cov(Fr[:,1:].T)/len(Fr);W=np.linalg.inv(S+1e-9*np.eye(9));Cv=np.linalg.inv(A.T@W@A);x=Cv@A.T@W@d;L=np.linalg.cholesky(W).T;xn=nnls(L@A,L@d)[0];p0=1-xn.sum()
    se=np.sqrt(np.diag(Cv));vs=float(np.sqrt(np.ones(9)@Cv@np.ones(9)));np.savez(f"scratch/donorlink/vs/{os.environ.get('C2','comp2')}_{T}.npz",Ft=Ft,Fr=Fr,Sm=Sm,x=x,Cv=Cv,xn=xn,y=y,nR=nR,A=A,d=d,W=W);return T,int(nt_),x*nt_,se*nt_,xn*nt_,x.sum()*nt_,vs*nt_,len(Fr)
if __name__=='__main__':
    from src.data import TABLES
    spec=sys.argv[1].split(',');TB=sys.argv[2].split(',');nt,nj=int(sys.argv[3]),int(sys.argv[4]);K=int(sys.argv[5]) if len(sys.argv)>5 else 4;C=np.load('scratch/donorlink/post10_f1d.npz')['C'];t0=time.time();Path('scratch/donorlink/vs').mkdir(exist_ok=True);__import__('scratch.donorlink.savem',fromlist=['x']).settings('cmp_'+os.environ.get('C2','comp2').replace('/','_'),batches=spec,tables=TB,trees=nt,folds=K,seeds='LightGBM random_state = fold; folds default_rng([3, table number])')
    for T,n,x,se,xn,tot,vs,nr in Parallel(n_jobs=nj,return_as='generator_unordered')(delayed(one)(T,spec,nt,K) for T in TB):
        i=list(TABLES).index(T);print(f'{T} test {n} reals {nr} | '+' '.join(f'G{g+1} {x[g]:.0f}+-{se[g]:.0f}' for g in range(9))+f' | total {tot:.0f}+-{vs:.0f}\n     nonneg '+' '.join(f'{v:.0f}' for v in xn)+f' = {xn.sum():.0f} | f1d '+' '.join(f'{v:.0f}' for v in C[i][1:])+f' = {C[i][1:].sum():.0f} ({time.time()-t0:.0f}s)',flush=True)
