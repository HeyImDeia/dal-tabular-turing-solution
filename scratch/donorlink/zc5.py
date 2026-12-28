"""Row probabilities and composition moments from simulated batches only: ten-class trees without test rows, labelled rows or older models. The training data are two disjoint groups of worlds (two batches, or two pairs of splits of one batch); the trees of one group score the other group. Visible reals are scored by trees that did not see them (folds over real rows). Moment equation as in zc2.py: mean posterior vector of the test rows = share_0 x mean over visible reals + sum share_g x mean over simulated rows of g.
usage: C2=PREFIX zc5.py "CACHE@SPLITS,CACHE@SPLITS" tables trees jobs folds PREDTAG ; e.g. "150@01,150@23", or several batches per group "232+236@0123,233+238@0123" -> scratch/donorlink/vs/<PREFIX>_<T>.npz and scratch/g6hunt/pred/<PREDTAG>/<T>.npz (query rows, ten classes); models and settings in mdl/cmp_<PREFIX>"""
import sys,os,time,warnings;warnings.filterwarnings('ignore')
import numpy as np
from pathlib import Path
from joblib import Parallel,delayed
from scipy.optimize import nnls
XC='scratch/donorlink/xc/'
def one(T,spec,nt,K,tag):
    import lightgbm as lgb,warnings;warnings.filterwarnings('ignore')
    from scratch.donorlink import savem as SM
    from scratch.donorlink.zc2 import halves
    from src.data import read_table
    from src.split import split
    from scratch.donorlink.g8ok import keep
    C2=os.environ['C2'];t=read_table(T);s=split(t);y=np.asarray(t.y)[s.query];nr=len(s.ref);n=len(y);B=[]
    for c in spec:
        Ns,sp=c.split('@');V,G,R,I=[],[],[],[]
        for z_,N,r in [(z_,N,int(r)) for z_,N in enumerate(Ns.split('+')) for r in sp]:
            h=halves(T,nr,4+4*int(N))
            with np.load(f'{XC}z{N}8a/{T}_{r}.npz',allow_pickle=True) as a:g=a['g'].astype(int);v=a['V'][0].astype('f4');kp=keep(f'z{N}8a',T,g,a['k'])
            i=np.full(len(g),-1);assert (g==0).sum()==len(h[r]),(T,c,r);i[g==0]=h[r];i[g==99]=nr+np.arange(n);V.append(v[kp]);G.append(g[kp]);R.append(np.full(kp.sum(),4*z_+r));I.append(i[kp])
        B.append([np.concatenate(v) for v in (V,G,R,I)])
    fo=np.random.default_rng([3,int(T[1:])]).permutation(nr+n)%K;hold=nr+np.flatnonzero(y==0);Ft=np.zeros((n,10));nT=0;Fr=np.zeros((nr+n,10));nR=np.zeros(nr+n);Sm=np.zeros((9,10));nS=0;AU=np.zeros(9);nA=0
    from scipy.stats import rankdata
    for a in range(len(B)):
        X,G,R,I=B[a];Vt,Gt,Rt,It=B[(a+1)%len(B)]
        for k in range(K):
            isr=(G==0)|np.isin(I,hold);m=((G>0)&(G<99))|(isr&(fo[np.maximum(I,0)]!=k));Y=np.where(isr,0,G)[m];w=(1/np.bincount(Y,minlength=10))[Y];c=lgb.LGBMClassifier(n_estimators=nt,learning_rate=.05,num_leaves=7,min_child_samples=20,colsample_bytree=.06,max_bin=63,subsample=.7,subsample_freq=1,reg_lambda=5,verbose=-1,n_jobs=int(os.environ.get('NJ','3')),random_state=k).fit(X[m],Y,sample_weight=w/w.mean());SM.tree(c,'cmp_'+C2.replace('/','_'),f'{T}_{a}_{k}');P=c.predict_proba(Vt)
            for r in np.unique(Rt):
                q=(Rt==r)&(Gt==99);Ft+=P[q];nT+=1
                for g in range(1,10):Sm[g-1]+=P[(Rt==r)&(Gt==g)].mean(0)
                nS+=1
            z=((Gt==0)|np.isin(It,hold))&(fo[np.maximum(It,0)]==k);np.add.at(Fr,It[z],P[z]);np.add.at(nR,It[z],1)
            # honest detection AUC per generator on simulated rows of the other group and unseen reals
            s=-np.log(P[:,0]+1e-9);s0=s[z]
            for g in range(1,10):s1=s[Gt==g];rk=rankdata(np.r_[s1,s0]);AU[g-1]+=(rk[:len(s1)].sum()-len(s1)*(len(s1)+1)/2)/len(s1)/len(s0)
            nA+=1
    Ft/=nT;Sm/=nS;ok=nR>0;Fr=Fr[ok]/nR[ok,None];te=y<0;Fe=Ft[te];m0=Fr.mean(0);mt=Fe.mean(0);nt_=te.sum();A=(Sm-m0).T[1:];d=(mt-m0)[1:];p0=.78
    for it in range(3):
        S=np.cov(Fe[:,1:].T)/nt_+p0**2*np.cov(Fr[:,1:].T)/len(Fr);W=np.linalg.inv(S+1e-9*np.eye(9));Cv=np.linalg.inv(A.T@W@A);x=Cv@A.T@W@d;L=np.linalg.cholesky(W).T;xn=nnls(L@A,L@d)[0];p0=1-xn.sum()
    f=Path(f'scratch/donorlink/vs/{C2}_{T}.npz');f.parent.mkdir(parents=True,exist_ok=True);np.savez(f,Ft=Ft,Fr=Fr,Sm=Sm,x=x,Cv=Cv,xn=xn,y=y,nR=nR,A=A,d=d,W=W,au=AU/nA);o=Path('scratch/g6hunt/pred')/tag;o.mkdir(parents=True,exist_ok=True);np.savez_compressed(o/f'{T}.npz',P=Ft[None].astype('f4'));return T,int(nt_),xn*nt_,x*nt_,np.sqrt(np.diag(Cv))*nt_,AU/nA
if __name__=='__main__':
    spec=sys.argv[1].split(',');TB=sys.argv[2].split(',');nt,nj,K,tag=int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6];t0=time.time();__import__('scratch.donorlink.savem',fromlist=['x']).settings('cmp_'+os.environ['C2'].replace('/','_'),batches=spec,tables=TB,trees=nt,folds=K,seeds='random_state = fold')
    for T,n,xn,x,se,au in Parallel(n_jobs=nj,return_as='generator_unordered')(delayed(one)(T,spec,nt,K,tag) for T in TB):print(f'{T} test {n} | expected rows '+' '.join(f'G{g+1} {xn[g]:.0f}({x[g]:.0f}+-{se[g]:.0f})' for g in range(9))+f' | detection on simulated rows '+' '.join(f'{v:.3f}' for v in au)+f' ({time.time()-t0:.0f}s)',flush=True)
