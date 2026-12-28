"""Scores for the composition estimate (post17.py). As zc6.py: trees (LightGBM, ten classes with equal weights) of one group of batches score the test rows, the reals and the simulated rows of the other group, with all inputs of the final models (LKDIR). New: (1) every query row has a fold; its model never saw the row or a simulated copy of it (vs/par, like CLEAN=1 of the final models); (2) the scores of every view are stored one by one, because post17.py applies the shares of the test as prior to every single score before it averages.
usage: C2=PREFIX LKDIR=.. zc7.py "232+236@0123,233+238@0123" tables trees jobs folds -> scratch/donorlink/vs/<PREFIX>_<T>.npz: y labels of the query rows; Q (group and view, query row, 10) scores of the query rows; I J S = row (reference reals 0..nr-1, then query rows), view and scores of the reference reals; G C W Z = generator, copy, view and scores (one per fold) of up to 700 simulated rows per generator and view, evenly from its copies; nr, au"""
import sys,os,time,warnings;warnings.filterwarnings('ignore')
import numpy as np
from pathlib import Path
from joblib import Parallel,delayed
XC='scratch/donorlink/xc/';MODEL=(3,6,7,8,9)
def one(T,spec,nt,K):
    import lightgbm as lgb,warnings;warnings.filterwarnings('ignore')
    from scipy.stats import rankdata
    from scratch.donorlink.zc2 import halves
    from src.data import read_table
    from src.split import split
    from scratch.donorlink.g8ok import keep
    f=Path(f"scratch/donorlink/vs/{os.environ['C2']}_{T}.npz")
    if f.exists():return T,None,0,0,0
    LK=Path(os.environ['LKDIR']);t=read_table(T);s=split(t);y=np.asarray(t.y)[s.query];nr=len(s.ref);n=len(y);B=[];t0=time.time()
    for c in spec:
        Ns,sp=c.split('@');V,G,R,I,CK,PA=[],[],[],[],[],[]
        for z_,N in enumerate(Ns.split('+')):
            h_=LK/f'z{N}_{T}.npy';E=np.load(h_) if h_.exists() else None;o=0;h=halves(T,nr,4+4*int(N))
            with np.load(f'scratch/donorlink/vs/par/z{N}_{T}.npz') as q:pa=[q[f'p{r}'] for r in range(4)]
            for r in range(4):
                with np.load(f'{XC}z{N}8a/{T}_{r}.npz',allow_pickle=True) as a:g=a['g'].astype(int);v=a['V'][0].astype('f2');ck=a['k'].astype(int);kp=keep(f'z{N}8a',T,g,ck)
                assert len(pa[r])==len(g),(T,N,r)
                if E is not None:v=np.hstack([v,E[o:o+len(g)].astype('f2')])
                o+=len(g)
                if str(r) not in sp:continue
                i=np.full(len(g),-1);assert (g==0).sum()==len(h[r]),(T,c,r);i[g==0]=h[r];i[g==99]=nr+np.arange(n);V.append(v[kp]);G.append(g[kp]);R.append(np.full(kp.sum(),4*z_+r));I.append(i[kp]);CK.append(ck[kp]);PA.append(pa[r][kp])
            assert E is None or o==len(E),(T,N,o,len(E))
        B.append([np.concatenate(v) for v in (V,G,R,I,CK,PA)])
    fo=np.random.default_rng([3,int(T[1:])]).permutation(nr+n)%K;hold=nr+np.flatnonzero(y==0);AU=np.zeros(9);nA=0;QS=[];RI=[];RV=[];RS=[];SG=[];SC=[];SW=[];SZ=[];nC=0;nV=0
    for a in range(len(B)):
        X,G,R,I,_,PA=B[a];Vt,Gt,Rt,It,Kt,_=B[(a+1)%len(B)];vs=np.unique(Rt);pick=[]
        for r in vs:
            for g in range(1,10):
                q=np.flatnonzero((Rt==r)&(Gt==g));cs=np.unique(Kt[q]) if g in MODEL else [None]
                for c_ in cs:u=(q if c_ is None else q[Kt[q]==c_])[:700//len(cs)];pick.append(u);SG.append(np.full(len(u),g));SC.append(np.full(len(u),nC));SW.append(np.full(len(u),nV+int(r)));nC+=1
        pick=np.concatenate(pick);z=[];Qa=np.full((len(vs),n,10),np.nan,'f4');isq=Gt==99;ref=Gt==0
        for k in range(K):
            isr=np.isin(I,hold)|(G==0);cp=((PA>=0)&(fo[nr+np.maximum(PA,0)]==k)).any(1);m=((G>0)&(G<99)&~cp)|(isr&(fo[np.maximum(I,0)]!=k));Y=np.where(isr,0,G)[m];w=(1/np.bincount(Y,minlength=10))[Y];c=lgb.LGBMClassifier(n_estimators=nt,learning_rate=.05,num_leaves=7,min_child_samples=20,colsample_bytree=.06,max_bin=63,subsample=.7,subsample_freq=1,reg_lambda=5,verbose=-1,n_jobs=int(os.environ.get('NJ','3')),random_state=k).fit(X[m].astype('f4'),Y,sample_weight=w/w.mean())
            P=c.predict_proba(Vt[pick].astype('f4'));z.append(P.astype('f4'));u=np.flatnonzero((isq|ref)&(fo[np.maximum(It,0)]==k));Pr=c.predict_proba(Vt[u].astype('f4'));q=isq[u];vi=np.searchsorted(vs,Rt[u]);Qa[vi[q],It[u][q]-nr]=Pr[q];RI.append(It[u][~q]);RV.append(nV+vi[~q]);RS.append(Pr[~q].astype('f4'))
            l=np.log(P[:,0]+1e-9);gp=Gt[pick];h0=np.isin(It[u],hold)|~q;l0=np.log(Pr[h0,0]+1e-9)
            for g in range(1,10):l1=l[gp==g];rk=rankdata(np.r_[-l1,-l0]);AU[g-1]+=(rk[:len(l1)].sum()-len(l1)*(len(l1)+1)/2)/len(l1)/len(l0)
            nA+=1
        assert not np.isnan(Qa).any();QS.append(Qa);SZ.append(np.stack(z,1));nV+=len(vs)
    f.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,y=y,nr=nr,Q=np.concatenate(QS),I=np.concatenate(RI),J=np.concatenate(RV),S=np.concatenate(RS),G=np.concatenate(SG),C=np.concatenate(SC),W=np.concatenate(SW),Z=np.concatenate(SZ),au=AU/nA);return T,AU/nA,int((y<0).sum()),nV,time.time()-t0
if __name__=='__main__':
    spec=sys.argv[1].split(',');TB=sys.argv[2].split(',');nt,nj,K=int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5])
    for T,au,n,v,tm in Parallel(n_jobs=nj,return_as='generator_unordered')(delayed(one)(T,spec,nt,K) for T in TB):print(T,'done before' if au is None else f'test rows {n} views {v} | detection '+' '.join(f'{x:.3f}' for x in au)+f' ({tm:.0f}s)',flush=True)
