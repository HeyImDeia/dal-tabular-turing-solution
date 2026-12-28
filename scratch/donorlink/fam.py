"""Families of tables: pairs of tables whose visible real rows come from the same kind of source. Columns are matched on their marginals (ranked level shares, standardised quantiles, number of distinct values), then the matched columns must show the same associations (mutual information matrices). No single records are compared.
usage: fam.py -> list of pairs, scratch/donorlink/vs/fam.npz"""
import sys,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from scipy.optimize import linear_sum_assignment
from src.data import TABLES,read_table
def nmi(a,b,ka,kb):
    c=np.bincount(a*kb+b,minlength=ka*kb).reshape(ka,kb)/len(a);p,q=c.sum(1),c.sum(0);m=c>0;I=(c[m]*np.log(c[m]/np.outer(p,q)[m])).sum();h=lambda v:-(v[v>0]*np.log(v[v>0])).sum();bias=(ka-1)*(kb-1)/2/len(a);return max(I-bias,0)/max(np.sqrt(h(p)*h(q)),1e-9)
def info(T):
    t=read_table(T);R=t.x[np.asarray(t.y)==0];C=list(t.x.columns);P={};B={}
    for c in C:
        if c in t.num:
            x=R[c].to_numpy(float);P[c]=('n',np.quantile((x-x.mean())/x.std(),np.linspace(.02,.98,25)),pd.Series(x).value_counts(normalize=True).iloc[0]);v=np.unique(np.quantile(x,np.linspace(0,1,9)[1:-1]));B[c]=(np.searchsorted(v,x,'right'),len(v)+1)
        else:
            s=R[c].astype(str).value_counts(normalize=True);P[c]=('c',s.to_numpy(),(s.index=='L_RARE').any());B[c]=(pd.factorize(R[c].astype(str))[0],R[c].nunique())
    M=np.array([[nmi(B[a][0],B[b][0],B[a][1],B[b][1]) if a!=b else 0 for b in C] for a in C]);return T,len(R),C,P,M
def dist(p,q,n,m):
    if p[0]!=q[0]:return 9.
    if p[0]=='n':return float(np.abs(p[1]-q[1]).mean()+abs(p[2]-q[2])*2)
    k=max(len(p[1]),len(q[1]));a,b=np.pad(p[1],(0,k-len(p[1]))),np.pad(q[1],(0,k-len(q[1])));return float(np.abs(a-b).sum()/2)
def pair(A,B,thr=.09):
    a,b=A,B;D=np.array([[dist(a[3][c],b[3][e],a[1],b[1]) for e in b[2]] for c in a[2]]);best=None
    # alternate marginal distance and association profile
    i,j=linear_sum_assignment(np.minimum(D,.5))
    for _ in range(4):
        ok=D[i,j]<thr
        if ok.sum()<3:break
        Mi,Mj=a[4][:,i[ok]],b[4][:,j[ok]];N=np.array([[np.abs(Mi[x]-Mj[y]).mean() for y in range(len(b[2]))] for x in range(len(a[2]))]);i,j=linear_sum_assignment(np.minimum(D,.5)+3*N)
    ok=D[i,j]<thr;i,j=i[ok],j[ok]
    if len(i)<3:return a[0],b[0],0,9,0,''
    u=np.triu_indices(len(i),1);x,y=a[4][np.ix_(i,i)][u],b[4][np.ix_(j,j)][u];return a[0],b[0],len(i),float(np.abs(x-y).mean()),float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()+1e-12)),' '.join(f'{a[2][p]}={b[2][q]}' for p,q in zip(i,j))
if __name__=='__main__':
    I=Parallel(n_jobs=6)(delayed(info)(T) for T in TABLES);R=Parallel(n_jobs=6)(delayed(pair)(I[x],I[y]) for x in range(38) for y in range(x));D=pd.DataFrame(R,columns=['A','B','cols','mad','cos','map']);D['na']=D.A.map({v[0]:len(v[2]) for v in I});D['nb']=D.B.map({v[0]:len(v[2]) for v in I});D['ra']=D.A.map({v[0]:v[1] for v in I});D['rb']=D.B.map({v[0]:v[1] for v in I});D.to_pickle('scratch/donorlink/vs/fam.pkl')
    E=D[(D.cols>=4)&(D.cos>.9)].copy();E['frac']=E.cols/np.minimum(E.na,E.nb);E=E.sort_values(['frac','cos'],ascending=False)
    for _,r in E.head(70).iterrows():print(f'{r.A}({r.ra} rows,{r.na} col) {r.B}({r.rb},{r.nb}) matched {r.cols} assoc cos {r.cos:.3f} mad {r["mad"]:.3f}')
