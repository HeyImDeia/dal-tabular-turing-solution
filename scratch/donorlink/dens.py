"""Explicit log densities of rows under generator model families fitted on half A of the reference reals (B feeds the simulated copying generators, so no simulated row shares a source record with these fits).
Columns: 0 independent marginals, 1 ARF (G7: adversarial random forest, leaf-wise truncated normals), 2 sequential CART donors (G4), 3 sequential random-forest donors (G1), 4 two-block marginal product (G2 cut).
usage: dens.py OUT reps T07,T23|all|lab ; writes scratch/donorlink/dens/OUT/<T>_<rep>.npz with q (query rows), B (rows of half B), g<g> (pool rows of pools.frame / half2 order)"""
import sys,time,os,warnings;warnings.filterwarnings('ignore');sys.path.insert(0,'.')
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import log_ndtr,ndtri,logsumexp
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.tree import DecisionTreeClassifier as DC,DecisionTreeRegressor as DR
OUTD=Path('scratch/donorlink/dens')
def leaf_sampler(L,rng,n):
    """L: n_obs x n_trees leaf ids. Draw n (tree, leaf) by picking random (obs, tree) pairs; returns n x d index draws function"""
    N,T=L.shape;tr=rng.integers(0,T,n);ob=rng.integers(0,N,n);return tr,L[ob,tr]
def arf_fit(X,nt=30,mn=5,mi=10,rng=None):
    n,d=X.shape;S=np.column_stack([rng.permutation(X[:,j]) for j in range(d)]);y=np.r_[np.zeros(n),np.ones(n)];mk=lambda:RF(n_estimators=nt,min_samples_leaf=mn,oob_score=True,random_state=int(rng.integers(1<<30)))
    c0=mk().fit(np.r_[X,S],y);a=[c0.oob_score_];it=0
    while a[-1]>.5 and it<mi:
        L=c0.apply(X);tr,lf=leaf_sampler(L,rng,n);S=np.empty_like(X)
        for t in np.unique(tr):
            r=np.flatnonzero(tr==t);o=np.argsort(L[:,t],kind='stable');s=L[o,t];lo=np.searchsorted(s,lf[r],'left');hi=np.searchsorted(s,lf[r],'right')
            for j in range(d):S[r,j]=X[o[lo+(rng.random(len(r))*(hi-lo)).astype(int)],j]
        c1=mk().fit(np.r_[X,S],y);a.append(c1.oob_score_);it+=1
        if a[-1]<=.5 or it>=mi or a[-1]>a[-2]:break
        c0=c1
    return c0,a
def prune(tree,leaf_real,mn):
    left,right=tree.children_left,tree.children_right;lv=np.flatnonzero(left<0);u,c=np.unique(leaf_real,return_counts=True);tp=np.r_[u[c<mn],np.setdiff1d(lv,u)]
    while len(tp):
        for q in tp:
            p=np.flatnonzero(left==q)
            if len(p):left[p]=right[p]
            else:p=np.flatnonzero(right==q);right[p]=left[p]
        tp=np.flatnonzero(np.isin(left,tp))
def bounds(tree,d):
    n=tree.node_count;lo=np.full((n,d),-np.inf);hi=np.full((n,d),np.inf);l,r,f,th=tree.children_left,tree.children_right,tree.feature,tree.threshold;st=[0]
    while st:
        k=st.pop()
        if l[k]<0:continue
        for ch,isl in((l[k],True),(r[k],False)):
            if l[k]==r[k]:lo[ch],hi[ch]=lo[k],hi[k]  # pruned split: both children point to the same node, no constraint
            else:
                lo[ch],hi[ch]=lo[k].copy(),hi[k].copy()
                if isl:hi[ch,f[k]]=min(hi[ch,f[k]],th[k])
                else:lo[ch,f[k]]=max(lo[ch,f[k]],th[k])
            st.append(ch)
            if l[k]==r[k]:break
    return lo,hi
def ldiff(a,b):  # log(Phi(b)-Phi(a)), b>a
    s=a>0;a2,b2=np.where(s,-b,a),np.where(s,-a,b);x=log_ndtr(b2);y=log_ndtr(a2);return x+np.log1p(-np.exp(np.minimum(y-x,-1e-12)))
def arf_logpdf(c,X,isc,Q,scale):
    """log mean over trees of coverage * product of leaf-wise densities (numeric: truncated normal in units of the column sd; categorical: leaf frequency)"""
    n,d=X.shape;nu=np.flatnonzero(~isc);ca=np.flatnonzero(isc);out=[]
    for e in c.estimators_:
        t=e.tree_;prune(t,e.apply(X),5);L=e.apply(X);W=e.apply(Q);u,inv,cnt=np.unique(L,return_inverse=True,return_counts=True);pos=np.full(t.node_count,-1);pos[u]=np.arange(len(u));k=pos[W];ok=(k>=0);k=np.maximum(k,0);ok&=cnt[k]>1;lo,hi=bounds(t,d);lp=np.log(cnt[k]/n)
        if len(nu):
            m=np.stack([np.bincount(inv,X[:,j])/cnt for j in nu],1);v=np.stack([np.bincount(inv,X[:,j]**2) for j in nu],1)/cnt[:,None]-m**2;sd=np.sqrt(np.maximum(v,0)*(cnt/np.maximum(cnt-1,1))[:,None]);sd=np.maximum(sd,.01*scale[nu]);a=(lo[u][:,nu]-m)/sd;z=(hi[u][:,nu]-m)/sd;Z=ldiff(a,z);q=(Q[:,nu]-m[k])/sd[k];lp=lp+(np.maximum(-.5*q*q-.919-np.log(sd[k]/scale[nu])-Z[k],-9)).sum(1)
        for j in ca:
            K=int(max(X[:,j].max(),Q[:,j].max()))+1;f=np.zeros((len(u),K));np.add.at(f,(inv,X[:,j].astype(int)),1);f/=cnt[:,None];lp=lp+np.log(np.maximum(f[k,Q[:,j].astype(int)],.004))
        out.append(np.where(ok,lp,-1e3))
    return logsumexp(np.stack(out),0)-np.log(len(out))
def seq_logpdf(X,isc,U,Uq,Q,kind,leaf,order,rng,nt=10):
    """sum over columns of log p(x_j | leaf of a tree on the previous columns); numeric columns by a kernel on normal scores. U/Uq: normal scores of the training / query values"""
    n,d=X.shape;tot=np.zeros(len(Q));D=lambda M:np.hstack([np.eye(int(max(X[:,i].max(),Q[:,i].max()))+1)[M[:,i].astype(int)] if isc[i] else M[:,[i]] for i in pr])
    for a,j in enumerate(order):
        pr=order[:a];T=1 if (kind=='cart' or a==0) else nt;P=np.zeros(len(Q));K=int(max(X[:,j].max(),Q[:,j].max()))+1 if isc[j] else 0
        if a:A,Bq=D(X).astype('f'),D(Q).astype('f')
        for _ in range(T):
            ix=np.arange(n) if kind=='cart' or a==0 else rng.integers(0,n,n)
            if a==0:L=np.zeros(n,int);W=np.zeros(len(Q),int)
            else:
                m=(DC if isc[j] else DR)(min_samples_leaf=leaf,max_features='sqrt' if (kind=='rf' and isc[j]) else None,random_state=int(rng.integers(1<<30))).fit(A[ix],X[ix,j]);L=m.apply(A[ix]);W=m.apply(Bq)
            u,inv,cnt=np.unique(L,return_inverse=True,return_counts=True);k=np.searchsorted(u,W)
            if isc[j]:f=np.zeros((len(u),K));np.add.at(f,(inv,X[ix,j].astype(int)),1);g=np.bincount(X[:,j].astype(int),minlength=K)/n;f=(f+1.*g)/(cnt[:,None]+1.);P+=np.maximum(f[k,Q[:,j].astype(int)],1e-3)/T
            else:
                o=np.argsort(inv,kind='stable');v=U[ix,j][o];st=np.r_[0,np.cumsum(cnt)];p=np.zeros(len(Q));w=Uq[:,j]
                for l in range(len(u)):
                    r=np.flatnonzero(k==l)
                    if len(r):s=v[st[l]:st[l+1]];h=max(.08,1.06*min(s.std(),(np.subtract(*np.percentile(s,[75,25])))/1.34+1e-9)*len(s)**-.2);p[r]=np.exp(-.5*((w[r][:,None]-s[None])/h)**2).mean(1)/h*.3989
                P+=(.97*p+.03*np.exp(-.5*(w/1.5)**2)/1.5*.3989)/T
        tot+=np.log(np.maximum(P,1e-5))
    return tot
def one(a):
    n,rep,OUT=a;f=OUTD/OUT/f'{n}_{rep}.npz'
    if f.exists():return n,rep,0.
    t0=time.time();from src.data import read_table
    from src.split import split
    from scratch.donorlink.pools import frame
    from scratch.donorlink.half2 import halves_of,OUT as HALF,ncard
    t=read_table(n);s=split(t);cols=list(t.x.columns);num=list(t.num);ref=t.x.iloc[np.sort(s.ref)][cols].reset_index(drop=True);ia,ib=halves_of(n,rep,len(ref));h=pd.read_parquet(HALF/f'{n}_{rep}.parquet');P=[ref.iloc[ia],t.x.iloc[s.query][cols],ref.iloc[ib]]+[h[cols]]+[frame(n,g,cols,ref,num)[cols] for g in(3,6,7,8,9)];sz=np.cumsum([0]+[len(x) for x in P]);D=pd.concat(P,ignore_index=True);hi=[c for c in t.cat if ncard(ref[c])>10];isc=np.array([c in t.cat and c not in hi for c in cols]);M=np.column_stack([D[c].to_numpy(float) if c in num else pd.factorize(D[c].astype(str),sort=True)[0].astype(float) for c in cols]);nA=len(ia);X=M[:nA];Q=M[nA:];rng=np.random.default_rng([rep,t.index,3]);scale=np.where(X.std(0)>0,X.std(0),1.)
    U=np.zeros_like(M)
    for j in range(len(cols)):r=np.sort(X[:,j]);U[:,j]=ndtri(np.clip(((np.searchsorted(r,M[:,j],'left')+np.searchsorted(r,M[:,j],'right'))/2+.5)/(nA+1),.3/nA,1-.3/nA))
    UA,UQ=U[:nA],U[nA:];iscat=np.array([c in t.cat for c in cols]);o=np.arange(len(cols));F=[seq_logpdf(X,isc,UA,UQ,Q,'cart',10**6,[j],rng) for j in o];F0=np.sum(F,0)
    from scratch.donorlink.smv import hs
    c=min(1.,nA/hs(t));R=[];K=3
    for k in range(K):m,acc=arf_fit(X,rng=rng);R.append(arf_logpdf(m,X,iscat,Q,scale))
    F7=logsumexp(R,0)-np.log(K);O=[o,o[::-1],rng.permutation(o)];F4=np.mean([seq_logpdf(X,isc,UA,UQ,Q,'cart',max(3,round(30*c)),list(q),rng) for q in O],0);F1=np.mean([seq_logpdf(X,isc,UA,UQ,Q,'rf',max(3,round(20*c)),list(q),rng) for q in O[:2]],0)
    E=np.column_stack([F0,F7,F4,F1]).astype('f');z=sz[1:]-nA;f.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,q=E[:z[1]],B=E[z[1]:z[2]],h=E[z[2]:z[3]],g3=E[z[3]:z[4]],g6=E[z[4]:z[5]],g7=E[z[5]:z[6]],g8=E[z[6]:z[7]],g9=E[z[7]:z[8]]);return n,rep,time.time()-t0
if __name__=='__main__':
    from src.data import TABLES,read_table
    OUT,reps,tb=sys.argv[1:4];TT=TABLES if tb=='all' else [n for n in TABLES if (read_table(n).y>0).any()] if tb=='lab' else tb.split(',');J=[(n,r,OUT) for r in range(int(reps)) for n in sorted(TT,key=lambda n:-read_table(n).x.size)]
    with ProcessPoolExecutor(int(os.environ.get('W','10'))) as ex:
        for n,r,s in ex.map(one,J,chunksize=1):print(n,r,f'{s:.0f}s',flush=True)
