"""Real rows of the sister tables written in the coordinates of a table (T36, T23, T06; rows of the competition's own tables only): numbers on the table's own rounding grid, categories through the level maps learned on shared records.
pool(T) -> DataFrame with the table's columns plus __src (sister), __miss (name of the column without a partner, '' if none; its value is drawn from similar rows). Rows that two sisters share appear once. twins(T, X, S, Z) -> boolean matrix of full matches.
usage: pool.py check"""
import sys,os,numpy as np,pandas as pd
from src.data import TABLES,read_table
from scratch.links.lk import COL,DIV,CAT,info,code,lrs,tol,_c
def match(T,a,S,b):
    """full matches between coded rows a of T and b of S"""
    L=lrs(T,S);N=np.ones((len(a['c7']),len(b['c7'])),bool)
    for c in('n1','n2'):
        if c in a and c in b:N&=np.abs(a[c][:,None]-b[c][None])<=(tol(T,S) if c=='n1' else .1)
    for c in CAT:N&=L[c][a[c][:,None],b[c][None]]>1.
    return N
def certain(S):
    """rows of S used in the pool: visible reals and, with env POOLP=p, test rows whose probability of being real (first stage, k1) is above p"""
    from src.split import split
    y=np.asarray(read_table(S).y);k=y==0;p=float(os.environ.get('POOLP','0'))
    if p>0:
        i=list(TABLES).index(S);o=int(sum(len(split(read_table(q)).query) for q in TABLES[:i]));q=np.asarray(split(read_table(S)).query);P=np.load('scratch/donorlink/post10_k1.npz')['PO'][o:o+len(q)][:,0];k=k.copy();k[q[(y[q]<0)&(P>p)]]=True
    return k
def translate(T,S,seed=0):
    """visible reals of S in the coordinates of T"""
    a,b=info(T),info(S);L=lrs(T,S);t,s=read_table(T),read_table(S);X=s.x[certain(S)].reset_index(drop=True);z=code(S,X);n=len(X);rg=np.random.default_rng([seed,t.index,s.index]);o={};cT,m=COL[T],''
    x1=z['n1']*DIV[S]/DIV[S]  # common units (steps of T36/T06)
    v=np.round(x1) if DIV[T]==1 else np.round(x1*DIV[T]+(rg.integers(-DIV[T]//2,DIV[T]//2+1,n) if DIV[S]<DIV[T] else 0))
    g=a['g']['n1'];o[cT['n1']]=(v+a['z']['n1'])*g[0]+g[1]
    if 'n2' in cT:
        g=a['g']['n2'];o[cT['n2']]=(z['n2']+a['z']['n2'])*g[0]+g[1] if 'n2' in z else np.full(n,np.nan)
        if 'n2' not in z:m=cT['n2']
    ka=a['w']>.9
    for c in CAT:
        lv=a['lv'][c] if c!='e' else a['ec'];k=len(lv);pa=np.bincount(a['X'][c][ka],minlength=k+1)[:k]+.3;P=(L[c][:k]*pa[:,None])**1.6;P=P/P.sum(0);u=rg.random(n);C=np.cumsum(P[:,z[c]],0);i=(u[None]>C).sum(0).clip(0,k-1);v=np.array(lv,object)[i]
        if c=='e':w=[q.split('|') for q in v];o[cT['e1']]=[q[0] for q in w];o[cT['e2']]=[q[1] for q in w]
        else:o[cT[c]]=v
    d=pd.DataFrame(o)
    for c in t.x.columns:
        if c not in d:d[c]=np.nan;m=c
    d=d[list(t.x.columns)];d['__src']=S;d['__miss']=m;return d,z
def draw(D,c,don,num,seed):
    """values of the missing column c for the rows D, drawn from rows of don with similar other columns (leaves of a small tree)"""
    from sklearn.tree import DecisionTreeRegressor
    o=[q for q in don.columns if q!=c and not q.startswith('__')];J=pd.concat([don[o],D[o]],ignore_index=True);X=np.column_stack([J[q].to_numpy(float) if q in num else pd.factorize(J[q].astype(str),sort=True)[0] for q in o]);n=len(don);r=np.random.default_rng(seed);yv=don[c].to_numpy(float);k=DecisionTreeRegressor(min_samples_leaf=8,random_state=seed,max_features=.8).fit(X[:n],pd.Series(yv).rank().to_numpy());la,lb=k.apply(X[:n]),k.apply(X[n:]);v=np.empty(len(D))
    for l in np.unique(lb):v[lb==l]=r.choice(yv[la==l],(lb==l).sum())
    return v
def pool(T):
    if ('pool',T) in _c:return _c['pool',T]
    t=read_table(T);y=np.asarray(t.y);own=t.x[y==0].reset_index(drop=True);num=list(t.num);Ss=[S for S in COL if S!=T];Ss=sorted(Ss,key=lambda S:('n2' in COL[S])!=('n2' in COL[T]));o=[];zs=[]
    for S in Ss:
        d,z=translate(T,S);k=np.ones(len(d),bool)
        for S0,z0 in zs:k&=~match(S,z,S0,z0).any(1)
        zs.append((S,{c:v[k] for c,v in z.items()}));o.append(d[k])
    D=pd.concat(o,ignore_index=True)
    for c in sorted(set(D['__miss'])-{''}):
        don=pd.concat([own,D[D['__miss']==''][list(own.columns)]],ignore_index=True);w=(D['__miss']==c).to_numpy();D.loc[w,c]=draw(D[w],c,don,num,7)
    for c in num:D[c]=D[c].astype(float).round(6)
    _c['pool',T]=D;_c['poolz',T]={S:z for S,z in zs};return D
def shared(T,X):
    """pool rows that have a full match among the rows X of T"""
    D=pool(T);a=code(T,X);w=np.zeros(len(D),bool)
    for S,z in _c['poolz',T].items():w[(D['__src']==S).to_numpy()]=match(T,a,S,z).any(0)
    return w
if __name__=='__main__':
    for T in COL:
        t=read_table(T);y=np.asarray(t.y);own=t.x[y==0].reset_index(drop=True);D=pool(T);print(T,'own',len(own),'pool',len(D),D['__src'].value_counts().to_dict(),'without a partner column',D['__miss'].value_counts().to_dict(),'| pool rows with a twin among the own rows',int(shared(T,own).sum()))
        a=code(T,own)
        for S in _c['poolz',T]:
            z=_c['poolz',T][S];M=match(T,a,S,z);i,j=np.nonzero(M);g=(np.bincount(i,minlength=M.shape[0])[i]==1)&(np.bincount(j,minlength=M.shape[1])[j]==1);i,j=i[g],j[g];P=D[D['__src']==S].reset_index(drop=True).iloc[j].reset_index(drop=True);Q=own.iloc[i].reset_index(drop=True);print('  ',S,len(i),'unique twins; equal values',{c:round(float((np.abs(P[c].astype(float)-Q[c])<2e-6).mean() if c in t.num else (P[c].astype(str)==Q[c].astype(str)).mean()),3) for c in own.columns})
        for c in t.cat:
            f=pd.DataFrame({'own':own[c].astype(str).value_counts(normalize=True),'pool':D[c].astype(str).value_counts(normalize=True)}).fillna(0).sort_values('own',ascending=False);print('   ',c,' '.join(f'{k}:{v.own:.3f}/{v.pool:.3f}' for k,v in list(f.iterrows())[:9]))
        for c in t.num:print('   ',c,'quantiles own',np.round(own[c].quantile([.05,.25,.5,.75,.95]).to_numpy(),3),'pool',np.round(D[c].quantile([.05,.25,.5,.75,.95]).to_numpy(),3))
