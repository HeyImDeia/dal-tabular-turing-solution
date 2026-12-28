"""Column-symmetric donor generators: every value is copied from a row of a local group of similar training rows, independently per column.
cfg: m=knn (k nearest rows of a random base row) | km (k-means cluster, about k rows) | tree (leaf of an unsupervised tree, real against column-shuffled rows) | mo (leaf of a multi-output tree) ; k=group size ; met=std|mm|rank ; cw=weight of one-hot columns ; p=share of columns replaced (rest stays with the base row) ; it=repeats"""
import numpy as np,pandas as pd
from sklearn.neighbors import NearestNeighbors
def dsg(H,num,met,cw):
    P=[]
    for c in H.columns:
        if c in num:
            v=H[c].to_numpy(float)
            if met=='rank':v=pd.Series(v).rank().to_numpy()/len(v);v=(v-v.mean())/max(v.std(),1e-12)
            elif met=='mm':v=(v-v.min())/max(np.ptp(v),1e-12)
            else:v=(v-v.mean())/max(v.std(),1e-12)
            P.append(v[:,None])
        else:P.append(cw*pd.get_dummies(H[c]).to_numpy(float))
    return np.hstack(P)
def mix(H,num,cfg,n,seed):
    p=dict(m='knn',k='20',met='std',cw='1',p='1',it='1',self='1');p.update(dict(a.split('=') for a in cfg.split(';')));rng=np.random.default_rng(seed);N=len(H);k=int(p['k']);X=dsg(H,num,p['met'],float(p['cw']));d=H.shape[1];base=rng.integers(0,N,n)
    if p['m']=='knn':
        nb=NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X[base],return_distance=False);nb=nb[:,:k] if p['self']=='1' else nb[:,1:];D=nb[np.arange(n)[:,None],rng.integers(0,k,(n,d))]
    elif p['m']=='km':
        from sklearn.cluster import MiniBatchKMeans
        L=MiniBatchKMeans(max(1,N//k),n_init=1,random_state=int(rng.integers(1<<30))).fit(X).labels_;D=np.stack([rng.choice(np.flatnonzero(L==L[b]),d) for b in base])
    elif p['m'] in('tree','mo'):
        from sklearn.tree import DecisionTreeClassifier as DC,DecisionTreeRegressor as DR
        nt=10;pick=rng.integers(0,nt,n);D=np.zeros((n,d),int)
        for q in range(nt):
            if p['m']=='tree':
                own=np.column_stack([pd.factorize(H[c],sort=True)[0] if c not in num else H[c].to_numpy(float) for c in H.columns]).astype(float);S=np.column_stack([rng.permutation(own[:,j]) for j in range(d)]);t=DC(min_samples_leaf=k,max_features='sqrt',random_state=int(rng.integers(1<<30))).fit(np.vstack([own,S]),np.r_[np.ones(N),np.zeros(N)]);L=t.apply(own)
            else:t=DR(min_samples_leaf=k,max_features='sqrt',random_state=int(rng.integers(1<<30))).fit(X,X);L=t.apply(X)
            for i in np.flatnonzero(pick==q):D[i]=rng.choice(np.flatnonzero(L==L[base[i]]),d)
    if p['m']=='rk':
        # rank swapping: every value moves to a value whose rank is within w*N of its own (uni) or normally distributed around it (gau); categories: cm=rank (same rule on sorted codes, ties at random) or flip (marginal draw with probability pc)
        w=float(p.get('w','.05'));pc=float(p.get('pc','.1'));cm=p.get('cm','flip')
        for j,c in enumerate(H.columns):
            isn=c in num
            if isn or cm=='rank':
                key=H[c].to_numpy(float) if isn else pd.factorize(H[c].astype(str),sort=True)[0].astype(float);o=np.lexsort((rng.random(N),key));r=np.empty(N,int);r[o]=np.arange(N);e=(rng.random(n)*2-1)*w*N if p.get('ds','uni')=='uni' else rng.standard_normal(n)*w*N;q=r[base]+np.rint(e).astype(int);q=np.where(q<0,-q-1,q);q=np.where(q>=N,2*N-1-q,q);D_=o[q.clip(0,N-1)]
            else:D_=np.where(rng.random(n)<pc,rng.integers(0,N,n),base)
            if j==0:D=np.zeros((n,d),int)
            D[:,j]=D_
        return pd.DataFrame({c:H[c].to_numpy()[D[:,j]] for j,c in enumerate(H.columns)})
    if p['m'] in('nz','sm'):
        # nz: real row plus noise h (in SDs of the column, or on normal scores with sp=ns), categories redrawn from the marginal with probability pc ; sm: point between a base row and one of its k neighbours (share up to lam). numeric values are snapped to observed values
        from scipy.special import ndtri
        out={};h=float(p.get('h','.1'));pc=float(p.get('pc','.1'));B=NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X[base],return_distance=False) if p['m']=='sm' else None;b2=B[np.arange(n),rng.integers(1,k+1,n)] if B is not None else None;u=rng.random(n)*float(p.get('lam','1'))
        for j,c in enumerate(H.columns):
            if c in num:
                v=H[c].to_numpy(float);q=np.unique(v)
                if p.get('sp','raw')=='ns':
                    r=np.sort(v);f=lambda a:ndtri(np.clip((np.searchsorted(r,a,'left')+np.searchsorted(r,a,'right'))/2/N,.5/N,1-.5/N));z=f(v);qz=f(q);sd=1.
                else:z,qz,sd=v,q,v.std()
                a=z[base]+h*sd*rng.standard_normal(n) if p['m']=='nz' else z[base]+u*(z[b2]-z[base])
                if len(q)<2:out[c]=np.full(n,q[0]);continue
                i=np.searchsorted(qz,a).clip(1,len(q)-1);out[c]=np.where(a-qz[i-1]<=qz[i]-a,q[i-1],q[i])
            else:
                v=H[c].to_numpy();out[c]=np.where(rng.random(n)<pc,v[rng.integers(0,N,n)],v[base]) if p['m']=='nz' else np.where(rng.random(n)<u,v[b2],v[base])
        return pd.DataFrame(out)[list(H.columns)]
    if p['m']=='gc':
        # Gaussian copula: normal scores of ranks (ties broken at random), empirical correlation, values looked up by rank; categories ordered by co=freq|lab|rnd
        from scipy.special import ndtri,ndtr
        U=np.zeros((N,d));OR=[];co=p.get('co','freq')
        for j,c in enumerate(H.columns):
            if c in num:key=H[c].to_numpy(float)
            else:
                v=H[c].astype(str);f=v.value_counts();lv=list(f.index) if co=='freq' else sorted(f.index) if co=='lab' else list(rng.permutation(np.array(f.index,object)));key=v.map({a:i for i,a in enumerate(lv)}).to_numpy(float)
            o=np.lexsort((rng.random(N),key));OR.append(o);r=np.empty(N)
            if p.get('tie','rnd')=='mid':r[:]=(np.searchsorted(np.sort(key),key,'left')+np.searchsorted(np.sort(key),key,'right'))/2
            else:r[o]=np.arange(N)+.5
            U[:,j]=ndtri(np.clip(r/N,.5/N,1-.5/N))
        C=np.corrcoef(U.T);sh=float(p.get('sh','0'));C=(1-sh)*C+sh*np.eye(d);w,Q=np.linalg.eigh(C);G=rng.standard_normal((n,d))@(Q*np.sqrt(np.maximum(w,1e-9))).T;G/=np.sqrt((Q**2*np.maximum(w,1e-9)).sum(1))
        if 'df' in p:G=G/np.sqrt(rng.chisquare(float(p['df']),n)/float(p['df']))[:,None];from scipy.stats import t as T_;P=T_.cdf(G,float(p['df']))
        else:P=ndtr(G)
        D=np.stack([OR[j][np.minimum((P[:,j]*N).astype(int),N-1)] for j in range(d)],1)
    if p['m']=='jac':
        # every column is redrawn from a tree leaf given the other columns; it=1: all columns given the untouched base row (no chain); it>1 repeats from the result
        from sklearn.tree import DecisionTreeClassifier as DC,DecisionTreeRegressor as DR
        nt=int(p.get('nt','10'));D=np.repeat(base[:,None],d,1);enc=[]
        for c in H.columns:enc.append(H[c].to_numpy(np.float32)[:,None] if c in num else np.eye(H[c].nunique(),dtype=np.float32)[pd.factorize(H[c],sort=True)[0]])
        for _ in range(int(p['it'])):
            E=D.copy()
            for j,c in enumerate(H.columns):
                o=[q for q in range(d) if q!=j];XT=np.hstack([enc[q] for q in o]);XS=np.hstack([enc[q][D[:,q]] for q in o]);isn=c in num;y=H[c].to_numpy(np.float32) if isn else pd.factorize(H[c],sort=True)[0];pick=rng.integers(0,nt,n)
                for q in range(nt):
                    m=pick==q
                    if not m.any():continue
                    ix=rng.integers(0,N,N) if p.get('kd','rf')=='rf' else np.arange(N);M=(DR if isn else DC)(min_samples_leaf=k,max_features=None if isn or p.get('kd','rf')=='cart' else 'sqrt',random_state=int(rng.integers(1<<30))).fit(XT[ix],y[ix]);lt=M.apply(XT[ix]);ls=M.apply(XS[m]);od=np.argsort(lt,kind='stable');st=lt[od];lo=np.searchsorted(st,ls,'left');hi=np.searchsorted(st,ls,'right');E[m,j]=ix[od[lo+(rng.random(m.sum())*(hi-lo)).astype(int)]]
            D=E
    if float(p['p'])<1:keep=rng.random((n,d))>=float(p['p']);D=np.where(keep,base[:,None],D)
    return pd.DataFrame({c:H[c].to_numpy()[D[:,j]] for j,c in enumerate(H.columns)})
