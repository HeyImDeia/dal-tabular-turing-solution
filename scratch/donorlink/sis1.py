"""First test of sister tables as extra reference: T36, T23, T06 on their shared columns (n1, n2, c7, c4, c2, c3, cr). (1) records shared between the tables beyond chance, (2) log loss of held-out real T36 rows, column given the others, with own reference rows, own + sister rows, sister rows only."""
import sys,warnings;warnings.filterwarnings('ignore');sys.path.insert(0,'scratch/challenge/icldeps')
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from src.data import read_table
from src.split import split
from scratch.donorlink.latt import grid
AL={'T36':dict(n1='f01',n2='f10',c7='f02',c4='f04',c2='f05',c3='f07',cr='f08'),'T23':dict(n1='f10',n2='f04',c7='f08',c4='f09',c2='f06',c3='f02',cr='f07'),'T06':dict(n1='f05',c7='f10',c4='f02',c2='f07',c3='f03',cr='f06')};DIV={'T36':1,'T06':1,'T23':10}
def frame(T):
    t=read_table(T);y=np.asarray(t.y);m=AL[T];d=pd.DataFrame(index=range(len(y)))
    for k in('n1','n2'):
        if k not in m:d[k]=np.nan;continue
        x=t.x[m[k]].to_numpy(float);g=grid(x[y==0]);v=np.round((x-g[1])/g[0]);v=v-v[y==0].min();d[k]=v/DIV[T] if k=='n1' else v
    for k in('c7','c4','c2','c3','cr'):
        x=t.x[m[k]].astype(str);r=x[y==0].value_counts().index
        if k=='cr':mp={l:(0 if i==0 else 1 if l=='L_RARE' else 2 if i==(2 if 'L_RARE' in r[:2] else 1) else 3) for i,l in enumerate(r)}
        else:mp={l:i for i,l in enumerate([q for q in r if q!='L_RARE']+(['L_RARE'] if 'L_RARE' in r else []))}
        d[k]=x.map(mp).fillna(3).astype(int).to_numpy()
    return d,y,split(t)
def matchc7(A,B):
    """levels of the 7-level column of B in the order of A: largest likelihood of B's rows per level under A's conditional shares of the other columns"""
    o=np.zeros((7,7))
    for k in('c4','c2','c3','cr'):
        K=int(max(A[k].max(),B[k].max()))+1;PA=np.array([np.bincount(A[k][A.c7==i],minlength=K)+1. for i in range(7)]);PA/=PA.sum(1,keepdims=True);CB=np.array([np.bincount(B[k][B.c7==i],minlength=K) for i in range(7)]);o+=CB@np.log(PA).T
    q=np.quantile(A.n1,np.linspace(0,1,7)[1:-1]);bA,bB=np.searchsorted(q,A.n1),np.searchsorted(q,B.n1);PA=np.array([np.bincount(bA[A.c7==i],minlength=6)+1. for i in range(7)]);PA/=PA.sum(1,keepdims=True);o+=np.array([np.bincount(bB[B.c7==i],minlength=6) for i in range(7)])@np.log(PA).T
    n=np.array([(B.c7==i).sum() for i in range(7)]);sh=np.array([(A.c7==i).mean() for i in range(7)]);o+=n[:,None]*np.log(sh)[None];i,j=linear_sum_assignment(-o);s=np.sort(o-o[i,j][:,None],1)[:,::-1];return dict(zip(i,j)),s[:,:2].round(1)
if __name__=='__main__':
    F={T:frame(T) for T in AL};A,y,s=F['T36'];R=A[y==0]
    for T in('T23','T06'):
        B,yb,_=F[T];mp,sc=matchc7(R,B[yb==0]);B['c7']=B['c7'].map(mp);print(T,'c7 levels ->',mp)
    ks=['n1','c4','c2','c3','cr']
    def share(X,Y,cols,rare):
        key=lambda D:D[cols].round({'n1':0}).astype(str).agg('|'.join,axis=1);kx,ky=key(X[rare(X)]),set(key(Y));return np.mean([k in ky for k in kx]),len(kx)
    rare=lambda D:~D.n1.round().isin(R.n1.round().value_counts().index[:60])
    for T,cols in(('T23',ks+['n2']),('T23',ks+['n2','c7']),('T06',ks),('T06',ks+['c7'])):
        B,yb,_=F[T];own=np.random.default_rng(0).permutation(len(R));h=len(R)//2;print('rows of T36 with uncommon n1 that also occur in',T,cols,'%.3f of %d'%share(R,B[yb==0],cols,rare),'| chance level: half of T36 in the other half %.3f'%share(R.iloc[own[:h]],R.iloc[own[h:]],cols,rare)[0],'| T06 rows in T23 %.3f'%share(F['T06'][0],F['T23'][0],ks,rare)[0])
    import torch
    from tabicl import TabICLClassifier
    te=np.r_[s.query[y[s.query]==0],s.cal];ref=np.sort(s.ref);cols=['n1','n2','c7','c4','c2','c3','cr'];S=pd.concat([F[T][0][F[T][1]==0][cols] for T in('T23','T06')],ignore_index=True);O=A.iloc[ref][cols].reset_index(drop=True);Q=A.iloc[te][cols].reset_index(drop=True);qn={k:np.unique(np.quantile(O[k],np.linspace(0,1,9)[1:-1])) for k in('n1','n2')};lab=lambda D,k:np.searchsorted(qn[k],D[k].to_numpy(),'right') if k in qn else D[k].to_numpy();print('held-out rows',len(Q),'own',len(O),'sister',len(S));res={}
    for k in cols:
        X=[c for c in cols if c!=k and not(k=='n2' and False)];o=[]
        for n,D in(('own',O),('own+sister',pd.concat([O,S[S[k].notna()]],ignore_index=True)),('sister',S[S[k].notna()].reset_index(drop=True))):
            m=TabICLClassifier(n_estimators=8,device='cuda',random_state=0,checkpoint_version='tabicl-classifier-v2-20260212.ckpt',model_path='scratch/challenge/tabicl-classifier-v2-20260212.ckpt');m.fit(D[X].to_numpy(float),lab(D,k));P=m.predict_proba(Q[X].to_numpy(float));c=list(m.classes_);t=lab(Q,k);l=-np.log(np.array([P[i,c.index(v)] if v in c else 1e-4 for i,v in enumerate(t)])+1e-6);o.append(l)
        mg=np.bincount(lab(O,k).astype(int),minlength=8)+.5;mg=mg/mg.sum();l0=-np.log(mg[lab(Q,k).astype(int)]);res[k]=o;print(k,'marginal %.3f'%l0.mean(),'own %.3f own+sister %.3f sister %.3f'%tuple(v.mean() for v in o),'gain own->both %.3f +- %.3f'%((o[0]-o[1]).mean(),(o[0]-o[1]).std()/len(Q)**.5),flush=True)
    t=np.array([[v.sum() for v in res[k]] for k in cols]).sum(0)/len(Q);print('sum over columns: own %.3f own+sister %.3f sister %.3f'%tuple(t))
