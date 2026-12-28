"""Overlap of the linked tables T36, T23, T06 as further inputs. (1) Siblings: known rows with the same numbers (n1, n2) and the same slow categories (c4, c2, c3, d3, cr) but another c7 and / or e, counted in the allowed context of the own table and in both sisters. (2) Which records two tables share depends on the record (its numbers, its siblings): chance of a twin in each sister, learned on the visible reference reals only (LightGBM, eight parts; a reference row gets the prediction of the models that did not see it, everything else the mean), and how surprising the twin status of the row is under this chance.
usage: [LKPF=posterior file] [LK5DIR=folder read] [LK7DIR=folder written] lk7.py T N,N,.. -> LK7DIR/z<N>_<T>.npy = columns of LK5DIR + 32 new ones"""
import os,sys,time;import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from src.data import read_table
from src.split import split
from scratch.links import lk as K
SL=['c4','c2','c3','d3','cr'];FAM=list(K.COL);PS=.06;SD=2;NF=8
def sibs(T,S,A,B,w,bs=1500):
    """weights of the rows B of table S with equal numbers: twin, only c7 differs, only e differs, both differ, one slow category differs, slow categories equal and n1 near but unequal"""
    own=S==T;L=None if own else K.lrs(T,S);tol=.02 if own else K.tol(T,S);r=np.zeros((len(A['n1']),6),'f4')
    for s in range(0,len(r),bs):
        q=slice(s,s+bs);eq=lambda c:(A[c][q][:,None]==B[c][None]) if own else (L[c][A[c][q][:,None],B[c][None]]>1);d=np.abs(A['n1'][q][:,None]-B['n1'][None]);n2=np.abs(A['n2'][q][:,None]-B['n2'][None])<=.1 if 'n2' in A and 'n2' in B else np.ones(d.shape,bool);nn=(d<=tol)&n2;m=np.zeros(d.shape,'i1')
        for c in SL:m+=~eq(c)
        f7,fe=eq('c7'),eq('e');z=nn&(m==0);r[q]=np.stack([(z&f7&fe)@w,(z&~f7&fe)@w,(z&f7&~fe)@w,(z&~f7&~fe)@w,(nn&(m==1))@w,((d>tol)&(d<=np.maximum(.1*A['n1'][q][:,None],3.))&n2&(m==0))@w],1)
    return r
def key(X,num):return pd.util.hash_pandas_object(pd.DataFrame({c:(np.round(X[c].to_numpy(float),5)+0. if c in num else X[c].astype(str).to_numpy(object)) for c in X.columns}),index=False).to_numpy()
class Cover:
    """chance of a twin in each sister"""
    def __init__(s,T):
        from lightgbm import LGBMClassifier
        t=read_table(T);s.T,s.num=T,list(t.num);s.S=[q for q in FAM if q!=T];K.info(T);s.lv={c:sorted(t.x[c].astype(str).unique()) for c in t.x.columns if c not in t.num};R=t.x.iloc[np.sort(np.asarray(split(t).ref))].reset_index(drop=True);sb=s.sister(R);s.fold={};k=key(R,s.num);s.m={};s.log=[]
        for i,S in enumerate(s.S):
            v=(sb[i][:,0]>.5).astype(int);P=np.zeros(len(v))
            for mode in(0,1):
                D=s.frame(R,sb,mode,i);M=[]
                for sd in range(SD):
                    f=np.random.default_rng([sd,int(T[1:]),i]).permutation(len(v))%NF
                    for q in range(NF):M.append((sd,q,LGBMClassifier(n_estimators=240,learning_rate=.03,num_leaves=7,min_child_samples=15,colsample_bytree=.5,subsample=.7,subsample_freq=1,reg_lambda=10,verbose=-1,n_jobs=2,random_state=sd,max_cat_to_onehot=20,min_data_per_group=5).fit(D[f!=q],v[f!=q])))
                    s.fold[i,sd]=dict(zip(k,f))
                s.m[i,mode]=M;p=s.predict(D,k,i,mode);h=v.mean();ll=lambda p:-np.mean(np.log(np.where(v==1,p,1-p)));s.log.append(f'{T} in {S} share {h:.2f} gain {ll(np.full(len(v),h))-ll(p):.4f}{" with third table" if mode else ""}')
    def sister(s,X):A=K.code(s.T,X);return [sibs(s.T,S,A,K.info(S)['X'],K.info(S)['w']) for S in s.S]
    def frame(s,X,sb,mode,i):
        D=pd.DataFrame({c:(X[c].to_numpy(float) if c in s.num else pd.Categorical(X[c].astype(str),categories=s.lv[c])) for c in X.columns});u=1-i
        for k in range(1,6):D[f's{k}'],D[f'u{k}']=sb[i][:,k],sb[u][:,k]
        if mode:D['u0']=sb[u][:,0]
        return D
    def predict(s,D,k,i,mode):
        P=np.zeros(len(D));W=np.zeros(len(D))
        for sd,q,m in s.m[i,mode]:
            f=pd.Series(k).map(s.fold[i,sd]).fillna(-1).to_numpy().astype(int);u=(f<0)|(f==q)
            if u.any():P[u]+=m.predict_proba(D[u])[:,1];W[u]+=1
        return (P/W).clip(.01,.99)
def feats(cv,X,F,ctx):
    T=cv.T;t=read_table(T);lg=lambda v:np.log(.1+v);out=[]
    for r in range(4):
        A=K.code(T,X[r]);own=np.zeros((len(X[r]),6),'f4')
        for c in(0,1):
            e=np.flatnonzero(F[r]==c);B=K.code(T,t.x.iloc[ctx[r,c]])
            if len(e):own[e]=sibs(T,T,{a:v[e] for a,v in A.items()},B,np.ones(len(ctx[r,c]),'f4'))
        sb=cv.sister(X[r]);k=key(X[r],cv.num);tw=[(b[:,0]>.5) for b in sb];p0=[cv.predict(cv.frame(X[r],sb,0,i),k,i,0) for i in(0,1)];p1=[cv.predict(cv.frame(X[r],sb,1,i),k,i,1) for i in(0,1)];lo=lambda p:np.log(p/(1-p));su=lambda w,p:np.where(w,np.log(p/PS),np.log((1-p)/(1-PS)));s0=[su(tw[i],p0[i]) for i in(0,1)];s1=[su(tw[i],p1[i]) for i in(0,1)]
        out.append(np.column_stack([lg(own),lg(sb[0]),lg(sb[1]),lg(own[:,1:4].sum(1)+sb[0][:,1:4].sum(1)+sb[1][:,1:4].sum(1)),lg(sb[0][:,1:4].sum(1)+sb[1][:,1:4].sum(1)),lo(p0[0]),lo(p0[1]),lo(p1[0]),lo(p1[1]),s0[0],s0[1],s1[0],s1[1],s0[0]+s1[1],s0[1]+s1[0],(s0[0]+s1[1]+s0[1]+s1[0])/2,lo(1-(1-p0[0])*(1-p1[1]))]))
    return np.concatenate(out).astype('f4')
if __name__=='__main__':
    from scratch.links.lk5 import rowsf
    T=sys.argv[1];I=Path(os.environ.get('LK5DIR','scratch/links/lk5'));D=Path(os.environ.get('LK7DIR','scratch/links/lk7'));D.mkdir(exist_ok=True);t0=time.time();NN=[n for n in map(int,sys.argv[2].split(',')) if not (D/f'z{n}_{T}.npy').exists()]
    if NN:cv=Cover(T);print(' | '.join(cv.log),f'{time.time()-t0:.0f}s',flush=True)
    au=lambda a,b:(lambda r:(r[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(pd.Series(np.r_[a,b]).rank().to_numpy())
    for N in NN:
        f=D/f'z{N}_{T}.npy';X,F,ctx=rowsf(T,N);G=feats(cv,X,F,ctx);g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'].astype(int) for r in range(4)]);L=np.load(I/f.name);assert len(L)==len(G)==len(g),(len(L),len(G),len(g));np.save(f.with_suffix('.tmp.npy'),np.hstack([L,G]).astype('f2'));f.with_suffix('.tmp.npy').replace(f);y=np.asarray(read_table(T).y);q=np.asarray(split(read_table(T)).query);n99=(g==99).sum()//4;H=np.zeros(len(g),bool);H[g==99]=np.tile(y[q]==0,4);j=G.shape[1]-2
        print(T,N,G.shape,f'{time.time()-t0:.0f}s | surprise: AUC of reals above G1..G9: cached reals',' '.join(f'{au(G[g==0,j],G[g==k,j]):.3f}' for k in range(1,10)),'| hold-out reals',' '.join(f'{au(G[H,j],G[g==k,j]):.3f}' for k in range(1,10)),flush=True)
