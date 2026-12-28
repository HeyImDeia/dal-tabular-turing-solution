"""PC, light: real rows of T09 in the exact coordinates of T17 as list for the matched twin batches (simsis.py). Both tables describe groups of n whole numbers (t17in.py): share a/n, entropy, mean of n-1 whole numbers, deviation, standard error; raw numbers of T09 through its own decimal grid and offsets found with the counting rules (t17ex.py), then the grid of T17. Categories: level maps of sial4.py, made here again (3 s). The two tables share no records, so every row can be used in every surrounding; rows that equal a T17 row in three raw numbers are left out.
usage: LKPF=.. sel17.py "235 239 244 247" [P=.9 test rows of T09 with P(real) above it, 2 = none] -> t/sis/T17_T09_all.npz"""
import sys,os,numpy as np,pandas as pd
from pathlib import Path
from src.data import read_table,TABLES
from src.split import split
from scratch.links.unit3 import codes,G
from scratch.donorlink.sialign2 import apply
from scratch.donorlink.fam import info
from scratch.donorlink.sial4 import pair,rho
from scratch.links import t17in as T7
BB=sys.argv[1].split();PT=float(sys.argv[2]) if len(sys.argv)>2 else .9;T,S='T17','T09';t,s=read_table(T),read_table(S);y,ys=np.asarray(t.y),np.asarray(s.y);A=t.x[y==0].reset_index(drop=True);B0=s.x[ys==0]
i=list(TABLES).index(S);oo=int(sum(len(split(read_table(v)).query) for v in TABLES[:i]));qs=np.asarray(split(s).query);pr=np.zeros(len(ys));pr[qs]=np.load('scratch/donorlink/post10_k2.npz')['PO'][oo:oo+len(qs)][:,0];pr[ys==0]=1;pr[ys>0]=0;ps=np.flatnonzero((ys==0)|((ys<0)&(pr>PT)));B=s.x.iloc[ps].reset_index(drop=True);print(S,'visible',int((ys==0).sum()),'test rows above',PT,int(((ys<0)&(pr>PT)).sum()),'their mean P',pr[(ys<0)&(pr>PT)].mean().round(4) if ((ys<0)&(pr>PT)).any() else '')
P=dict(f08='f18',f02='f26',f14='f04',f10='f19',f04='f08');RO=dict(f08=17647,f02=0,f14=4348,f10=2085,f04=0);RT=dict(f08=18018,f02=4101,f14=0,f10=0,f04=0);X=apply(pair(T,S,info(T),info(S),rho(T),rho(S)),B)
for a,b in P.items():
    raw=codes(S,b,B[b].to_numpy(float))-codes(S,b,B0[b].to_numpy(float)).min()+RO[b if False else a];k=raw-RT[a]+codes(T,a,A[a].to_numpy(float)).min();g=G[T,a];X[a]=np.round(k*g[0]+g[1],6)
# the grid of T17 reproduces its own values?
for a in P:k=codes(T,a,A[a].to_numpy(float));print(a,'largest error of the grid on own rows',np.abs(np.round(k*G[T,a][0]+G[T,a][1],6)-A[a].to_numpy(float)).max(),'quantiles own',np.quantile(A[a],[0,.1,.5,.9,1]).round(3).tolist(),'T09',np.quantile(X[a],[0,.1,.5,.9,1]).round(3).tolist())
# a code that occurs in T17 gets T17's own spelling of the number (the grid is good to 1e-6 only)
for a in P:
    d_=dict(zip(codes(T,a,t.x[a].to_numpy(float)).tolist(),t.x[a].to_numpy(float).tolist()));kx=codes(T,a,X[a].to_numpy(float)).tolist();X[a]=[d_.get(q,v) for q,v in zip(kx,X[a].to_numpy(float).tolist())];print(a,'rows of T09 with a number that occurs in T17 %.3f'%np.mean([q in d_ for q in kx]),'T17 own rows with a number that occurs in another row %.3f'%(pd.Series(codes(T,a,A[a].to_numpy(float))).duplicated(keep=False).mean()))
X=X[list(t.x.columns)];bad=X.isna().any(axis=1).to_numpy();print('rows with an unknown level',int(bad.sum()));m=T7.M(say=True);fa,fb=m.feats(A),m.feats(X.assign(**{c:X[c].fillna(A[c].iloc[0]) for c in X}));print('rules (T17 own | rows of T09):',' '.join(f'{n}: {fa[:,j].mean():.2f}|{fb[:,j].mean():.2f}' for j,n in enumerate(T7.NAMES)))
ra=np.column_stack(m.raw(A)+(codes(T,'f02',A.f02.to_numpy(float)),)).astype(np.int64);rb=np.column_stack(m.raw(X)+(codes(T,'f02',X.f02.to_numpy(float)),)).astype(np.int64);al=t.x.reset_index(drop=True);rq=np.column_stack(m.raw(al)+(codes(T,'f02',al.f02.to_numpy(float)),)).astype(np.int64);tw=np.zeros(len(X),bool)
for u in range(0,len(rb),500):tw[u:u+500]=((np.abs(rb[u:u+500,None]-rq[None])<=1).sum(2)>=3).any(1)
print('rows of T09 equal to a row of T17 in three raw numbers',int(tw.sum()));ok=~tw&~bad
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
num=set(t.num)
def two(ix,seeds,lam=5.,ne=90):
    """out-of-fold probability of being a T17 row for the rows ix of the list, and the AUC"""
    Z=pd.concat([A,X.iloc[ix]],ignore_index=True);yy=np.r_[np.ones(len(A)),np.zeros(len(ix))];Z=np.column_stack([Z[c].to_numpy(float) if c in num else pd.factorize(Z[c].astype(str))[0] for c in t.x.columns]);Z=np.column_stack([Z,m.feats(pd.concat([A,X.iloc[ix]],ignore_index=True))[:,15]]);p=np.zeros(len(yy))
    for sd_ in range(seeds):
        f=np.random.default_rng(sd_).integers(0,4,len(yy))
        for k in range(4):p[f==k]+=lgb.LGBMClassifier(n_estimators=ne,num_leaves=8,learning_rate=.06,min_child_samples=40,reg_lambda=lam,colsample_bytree=.6,verbose=-1,n_jobs=2,random_state=sd_).fit(Z[f!=k],yy[f!=k]).predict_proba(Z[f==k])[:,1]/seeds
    return p[len(A):],roc_auc_score(yy,p)
ix=np.flatnonzero(ok);p,a0=two(ix,4);w=p/(1-p);w=w/np.quantile(w,.97);rg=np.random.default_rng([97,17,9]);acc=rg.random(len(ix))<w;print('two-sample AUC on raw numbers %.3f'%a0,'accepted',int(acc.sum()),'of',len(ix),'visible among them',int((ys[ps][ix[acc]]==0).sum()));_,a1=two(ix[acc],4);r_=rg.choice(ix,int(acc.sum()),replace=False);_,a2=two(r_,4);print('two-sample AUC after the choice %.3f'%a1,'(as many random rows %.3f)'%a2);keep=np.zeros(len(X),bool);keep[ix[acc]]=True
for a in P:print(a,'quantiles own',np.quantile(A[a],[.05,.25,.5,.75,.95]).round(3).tolist(),'chosen',np.quantile(X[a][keep],[.05,.25,.5,.75,.95]).round(3).tolist())
o=dict(mvis=np.zeros(len(X),bool),mhold=~ok,mtest=np.zeros(len(X),bool),mlab=np.zeros(len(X),bool),acc=keep)
for b in BB:o['elig_'+b]=np.repeat(keep[:,None,None],4,1).repeat(2,2)
Path('scratch/ideas/t/sis').mkdir(parents=True,exist_ok=True);np.savez_compressed(os.environ.get('OUTF') or f'scratch/ideas/t/sis/{T}_{S}_all.npz',cols=np.array(list(t.x.columns)),num=np.array(list(t.num)),pos=ps,vis=ys[ps]==0,pr=pr[ps],**o,**{'c_'+c:(X[c].to_numpy(float) if c in num else X[c].fillna('?').astype(str).to_numpy().astype(str)) for c in t.x.columns});print('SEL17DONE usable',int(keep.sum()))
