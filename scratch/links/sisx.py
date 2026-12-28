"""Inputs from sister tables (other random samples of the same source; rows of the competition's own tables only), newer version of siev.py with XGBoost. Real rows of the sister (visible ones, and unlabelled test rows with their probability of being real above .5 as weight) are written in the columns, scales and levels of table T (vs/sial4.pkl, alignment made without comparing single records). For every shared column boosted trees learn the distribution of the column given the other shared columns from these rows (numbers in quantile classes). Inputs of a row: log probability of every shared column and their sum. Number of trees: smallest log loss on the visible reference reals of T.
usage: [LKPF=file with PO] sisx.py OUTDIR T:S1+S2 N,N,.. [T:S ..N..] -> OUTDIR/z<N>_<T>.npy (rows in cache order) ; env NB (14) number of quantile edges, TSR (1) sister test rows as well"""
import sys,os,time,pickle,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,xgboost as xg
from pathlib import Path
from src.data import TABLES,read_table
from src.split import split
from scratch.donorlink.sialign2 import apply
PF=os.environ.get('LKPF','scratch/donorlink/post10_k1.npz');NB=int(os.environ.get('NB','14'));TSR=int(os.environ.get('TSR','1'));MISS=-9.;ITS=(40,80,120,160,240,320,450,600);DEV=os.environ.get('DEV','cpu');NT=int(os.environ.get('NT','3'))
def sister(T,S,P):
    """rows of S that are real or probably real, in T's columns, with weights"""
    t=read_table(S);y=np.asarray(t.y);i=list(TABLES).index(S);o=int(sum(len(split(read_table(q)).query) for q in TABLES[:i]));q=np.asarray(split(t).query);w=np.where(y==0,1.,0.)
    if TSR:po=np.load(PF)['PO'][o:o+len(q),0];u=y[q]<0;w[q[u]]=np.where(po[u]>.5,po[u],0.)
    k=w>0;z=apply(P[(T,S)],t.x[k].reset_index(drop=True));return z,w[k]
def dens(T,sis,file='scratch/donorlink/vs/sial4.pkl'):
    P=pickle.load(open(file,'rb'));t=read_table(T);Z,W=zip(*[sister(T,S,P) for S in sis]);cols=[c for c in t.x.columns if any(c in z for z in Z)];Z=pd.concat([z.reindex(columns=cols) for z in Z],ignore_index=True);W=np.concatenate(W);num=[c for c in cols if c in t.num];C={c:sorted(set(t.x[c].astype(str))) for c in cols if c not in num};ED={c:np.unique(np.quantile(Z[c].dropna().astype(float),np.linspace(0,1,NB)[1:-1])) for c in num}
    def code(D,c):v=D[c];return pd.Categorical(v.astype(object).where(v.notna(),'?').astype(str),categories=C[c]).codes.astype(int)
    def enc(D):
        o={}
        for c in cols:
            if c in ED:o[c]=D[c].to_numpy(float).astype('f4')[:,None]
            else:k=code(D,c);v=np.zeros((len(D),len(C[c])),'f4');v[np.arange(len(D)),np.maximum(k,0)]=1;v[k<0]=np.nan;o[c]=v
        return o
    def lab(D,c):
        if c in ED:x=D[c].to_numpy(float);u=1e-3*max(ED[c][-1]-ED[c][0],1e-3);return np.where(np.isnan(x),-1,np.searchsorted(ED[c],x+u)).astype(int)
        return code(D,c)
    z=enc(Z);R=t.x.iloc[np.sort(np.asarray(split(t).ref))].reset_index(drop=True);r=enc(R);M={};info=[]
    for c in cols:
        X=[k for k in cols if k!=c];y=lab(Z,c);ok=y>=0;v,n=np.unique(y[ok],return_counts=True);ok&=np.isin(y,v[n>=5]);v=np.unique(y[ok]);cl=np.full(max(v.max(),999)+2,-1);cl[v]=np.arange(len(v));K=len(v);d=xg.QuantileDMatrix(np.hstack([z[k] for k in X])[ok],cl[y[ok]],weight=W[ok],max_bin=128);pa=dict(objective='multi:softprob',num_class=max(K,2),eta=.05,max_depth=0,max_leaves=12,grow_policy='lossguide',min_child_weight=6,colsample_bytree=.8,subsample=.7,reg_lambda=3,max_bin=128,tree_method='hist',device=DEV,nthread=NT,seed=0);b=None;yr=cl[lab(R,c)];dr=xg.DMatrix(np.hstack([r[k] for k in X]));best=None
        for q,it in enumerate(ITS):
            if best is not None and best[1]<ITS[max(q-2,0)]:break
            b=xg.train(pa,d,it-(ITS[q-1] if q else 0),xgb_model=b);p=b.predict(dr,iteration_range=(0,it));l=-np.log(np.maximum(p[np.arange(len(p)),yr],1e-4))[yr>=0].mean()
            if best is None or l<best[0]:best=(l,it)
        pm=np.bincount(cl[y[ok]],W[ok],minlength=K)/W[ok].sum();info.append((c,round(float(-np.log(np.maximum(pm[yr],1e-4))[yr>=0].mean()),3),round(float(best[0]),3),best[1]));M[c]=(X,b,cl,best[1])
    print(T,'<-','+'.join(sis),len(Z),'rows, columns',len(cols),'log loss on own reference reals (marginal -> model, trees):',' '.join(f'{c}:{a}->{b}({i})' for c,a,b,i in info),'gain',round(sum(a-b for _,a,b,_ in info),3),flush=True)
    def f(D):
        e=enc(D);o=[]
        for c in cols:
            X,b,cl,it=M[c];p=b.predict(xg.DMatrix(np.hstack([e[k] for k in X])),iteration_range=(0,it));k=lab(D,c);k=np.where(k<0,-1,cl[k]);o.append(np.where(k>=0,np.log(np.maximum(p[np.arange(len(p)),np.maximum(k,0)],1e-5)),MISS))
        o=np.column_stack(o);return np.column_stack([o,o.sum(1)]).astype('f4')
    return f
if __name__=='__main__':
    from scratch.donorlink.rawrows import rows
    O=Path(sys.argv[1]);O.mkdir(exist_ok=True,parents=True);t0=time.time()
    for a,ns in zip(sys.argv[2::2],sys.argv[3::2]):
        T,_,S=a.partition(':');N=[n for n in ns.split(',') if not (O/f'z{n}_{T}.npy').exists()]
        if not N:continue
        f=dens(T,S.split('+'));print(T,f'fits {time.time()-t0:.0f}s',flush=True)
        for n in N:v=np.concatenate([f(R.reset_index(drop=True)) for R in rows(T,int(n))]);assert np.isfinite(v).all();np.save(O/f'z{n}_{T}.npy',v.astype('f2'));print(T,n,v.shape,f'{time.time()-t0:.0f}s',flush=True)
