"""Alignment of the visible real rows of table S to the columns, scales and levels of table T (same source, other random sample). Columns: famap.match (marginals + associations). Numbers: famap.scale (exact grids when possible, else quantile line). Levels: every level of S goes to the level of T whose rows look the same on the other aligned columns and whose share fits (assignment, repeated three times); left-over levels of S go to T's most similar small level or stay unknown (-1). No record of S is compared with a record of T.
Check: AUC of a classifier between T's reals and the aligned rows of S, numbers in 16 quantile bins of T (0.5 = same population).
usage: sialign.py -> scratch/donorlink/vs/sialign2.pkl {(T,S): dict(cols, maps)} and a table"""
import sys,warnings,pickle;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from scipy.optimize import linear_sum_assignment
from src.data import TABLES,read_table
from scratch.donorlink.fam import info
from scratch.donorlink.famap import match,scale
def reals(T):t=read_table(T);return t,t.x[np.asarray(t.y)==0].reset_index(drop=True)
def apply(m,X):
    """aligned frame of rows X of table S in T's columns; numbers on T's scale, levels as T's strings, unknown = None"""
    d={}
    for r in m['cols']:
        if r['num']:d[r['a']]=X[r['b']].to_numpy(float)*r['sg']*r['m']+r['o']
        else:d[r['a']]=X[r['b']].astype(str).map(r['lv']).to_numpy(object)
    return pd.DataFrame(d)
def levels(RT,RS,cols):
    """level maps of the categorical columns, from numbers and the other categorical columns"""
    F={}
    for r in cols:
        if r['num']:
            x=RT[r['a']].to_numpy(float);z=RS[r['b']].to_numpy(float)*r['sg']*r['m']+r['o'];q=np.unique(np.quantile(x,np.linspace(0,1,9)[1:-1]));F[r['a']]=(np.searchsorted(q,x,'right'),np.searchsorted(q,z,'right'),len(q)+1)
    C=[r for r in cols if not r['num']]
    for r in C:r['lv']=None
    for it in range(4):
        for r in C:
            a,b=RT[r['a']].astype(str),RS[r['b']].astype(str);la,lb=list(a.value_counts().index),list(b.value_counts().index);ia,ib=a.map({k:i for i,k in enumerate(la)}).to_numpy(),b.map({k:i for i,k in enumerate(lb)}).to_numpy();na,nb=np.bincount(ia),np.bincount(ib);pi=(na+.5)/na.sum();LL=np.zeros((len(lb),len(la)));k=0
            for c,(u,v,K) in F.items():
                if c==r['a']:continue
                ok=v>=0;P=np.zeros((len(la),K));np.add.at(P,(ia,u),1);g=np.bincount(u,minlength=K)+1.;P=(P+6*g/g.sum())/(na[:,None]+6);N=np.zeros((len(lb),K));np.add.at(N,(ib[ok],v[ok]),1);LL+=N@np.log(P).T;k+=1
            LL=LL/max(1.,k**.5);sh=np.array([[-.5*(n-nb.sum()*p)**2/(nb.sum()*p*(1-p)*(1+nb.sum()/na.sum())+.5+(.12*nb.sum()*p)**2) for p in pi] for n in nb]);S=LL+sh;S=S-S.max(1,keepdims=True);big=max(len(la),len(lb));W=np.full((len(lb),big),-60.);W[:,:len(la)]=np.maximum(S,-60);i,j=linear_sum_assignment(-W);mp={}
            for x,y in zip(i,j):
                if y<len(la) and W[x,y]>-25:mp[lb[x]]=la[y]
            for x in range(len(lb)):
                if lb[x] in mp:continue
                small=[y for y in range(len(la)) if la[y]=='L_RARE' or pi[y]<.05 or y==0];t=LL[x,small] if small else np.array([-99.]);mp[lb[x]]='L_RARE' if 'L_RARE' in la else (la[small[int(np.argmax(t))]] if small and nb[x]/nb.sum()<.05 else None)
            r['lv']=mp;cd={k:i for i,k in enumerate(la)};F[r['a']]=(ia,np.array([cd.get(mp[lb[q]],-1) if mp[lb[q]] is not None else -1 for q in ib]),len(la))
    return cols
def auc2(A,B,num):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    X=pd.concat([A,B],ignore_index=True);Z=np.column_stack([X[c].to_numpy(float) if c in num else pd.factorize(X[c].astype(str))[0].astype(float) for c in X.columns]);Z=Z+0;y=np.r_[np.zeros(len(A)),np.ones(len(B))];f=np.random.default_rng(0).integers(0,3,len(y));p=np.zeros(len(y));im=np.zeros(Z.shape[1])
    for k in range(3):m=lgb.LGBMClassifier(n_estimators=60,num_leaves=8,learning_rate=.08,min_child_samples=30,verbose=-1,n_jobs=1).fit(Z[f!=k],y[f!=k]);p[f==k]=m.predict_proba(Z[f==k])[:,1];im+=m.booster_.feature_importance('gain')
    return roc_auc_score(y,p),dict(zip(X.columns,(im/im.sum()).round(2)))
def pair(T,S,IT,IS):
    M=match(IT,IS)
    if len(M)<4:return None
    tT,RT=reals(T);tS,RS=reals(S);cols=[]
    for c,e,sg,d in M:
        r=dict(a=c,b=e,d=d,num=c in tT.num,sg=1)
        if r['num']:r.update(scale(RT[c].to_numpy(float),RS[e].to_numpy(float),sg))
        cols.append(r)
    cols=levels(RT,RS,cols);drop=[];hist=[]
    # columns whose alignment fails (they alone give the tables away) are dropped one by one
    while len(cols)>=4:
        A=RT[[r['a'] for r in cols]];B=apply(dict(cols=cols),RS)
        for r in cols:
            if r['num']:q=np.unique(np.quantile(A[r['a']],np.linspace(0,1,17)[1:-1]));A=A.assign(**{r['a']:np.searchsorted(q,A[r['a']]+1e-6)});B[r['a']]=np.searchsorted(q,B[r['a']]+1e-6)
        a,im=auc2(A,B,tT.num);hist.append(round(a,3))
        if a<.56 or len(cols)==4:break
        w=max(im,key=im.get);drop.append(w);cols=[r for r in cols if r['a']!=w]
    return dict(T=T,S=S,cols=cols,auc=a,hist=hist,drop=drop,nT=len(RT),nS=len(RS),ncol=len(IT[2]))
if __name__=='__main__':
    I={v[0]:v for v in Parallel(n_jobs=6)(delayed(info)(T) for T in TABLES)};D=pickle.load(open('scratch/donorlink/vs/famap.pkl','rb'));P=[(a,b) for (a,b),o in D.items() if len(o)>=4];P=P+[(b,a) for a,b in P];R=[r for r in Parallel(n_jobs=7)(delayed(pair)(a,b,I[a],I[b]) for a,b in P) if r];pickle.dump({(r['T'],r['S']):r for r in R},open('scratch/donorlink/vs/sialign2.pkl','wb'))
    for r in sorted(R,key=lambda r:(r['T'],-len(r['cols']))):
        if r['auc']<.6 and len(r['cols'])/r['ncol']>=.3:print(f"{r['T']} ({r['nT']} rows, {r['ncol']} columns) <- {r['S']} ({r['nS']} rows): {len(r['cols'])} columns, AUC between the tables {r['auc']:.3f} (first {r['hist'][0]}), dropped {r['drop']}, exact grids {sum(c.get('kind')=='grid' and c['ov']>.15 for c in r['cols'])}")
