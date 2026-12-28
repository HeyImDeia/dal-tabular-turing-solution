"""Exact products / quotients of columns with unknown zero points: t = a + b u + c v + d u v (covers t = k u v and u = k t / v). L1-like fit per triple; reports triples whose residual is within rounding for far more rows than the size of the residuals suggests.
usage: bilin.py [T,T|all]"""
import sys,numpy as np,warnings;warnings.filterwarnings('ignore')
from joblib import Parallel,delayed
from itertools import combinations
from src.data import TABLES,read_table
from scratch.links.lines import snap
def fit(A,b,it=40):
    w=np.ones(len(b));B=None
    for k in range(it):
        s=np.sqrt(w);x=np.linalg.lstsq(A*s[:,None],b*s,rcond=None)[0];r=np.abs(b-A@x);e=max(2e-6,np.median(r)*.6**min(k/3,20));w=1/np.maximum(r,e)**1.5;w/=w.max()
    return x,b-A@x
def work(T):
    t=read_table(T);y=np.asarray(t.y);X=t.x[y==0];C=[c for c in t.num if X[c].nunique()>12];V={c:X[c].to_numpy(float) for c in C};n=len(X);rg=np.random.default_rng(0);i=rg.permutation(n)[:900];o=[];tol={}
    for c in C:V[c],tol[c]=snap(T,c,V[c])
    mo={}
    for c in C:
        u,k=np.unique(np.round(V[c],5),return_counts=True);mo[c]=np.abs(V[c]-u[k.argmax()])>1e-4 if k.max()>.05*n else np.ones(n,bool)
    for a in C:
        for u,v in combinations([c for c in C if c!=a],2):
            m=mo[a]&mo[u]&mo[v];j=i[m[i]]
            if len(j)<150:continue
            U,W=V[u],V[v];A=np.c_[np.ones(n),U,W,U*W];x,r=fit(A[j],V[a][j]);R=np.abs(V[a]-A@x)[m];e=tol[a]+np.abs(x[1]+x[3]*W[m])*tol[u]+np.abs(x[2]+x[3]*U[m])*tol[v];h=(R<=1.3*e).mean();w=(R<=13*e).mean()
            if h>.15 and h>3*(w-h)/9+.05 and abs(x[3])>1e-4:
                # the same without the product (then it is only a linear relation)
                x0,_=fit(A[j][:,:3],V[a][j]);R0=np.abs(V[a]-A[:,:3]@x0)[m];h0=(R0<=1.3*(tol[a]+abs(x0[1])*tol[u]+abs(x0[2])*tol[v])).mean();o.append((h-h0,f'{T} {a} ~ {u} x {v}: within rounding {h:.3f} (x10 wider {w:.3f}; without product {h0:.3f}) of {m.sum()} | zero of {u} {-x[2]/x[3]:.4f} zero of {v} {-x[1]/x[3]:.4f} coef {np.round(x,5).tolist()}'))
    o.sort(reverse=True);return [f'{T}: {len(C)} columns, {len(o)} triples']+[z for _,z in o[:8]]
if __name__=='__main__':
    TT=TABLES if len(sys.argv)<2 or sys.argv[1]=='all' else sys.argv[1].split(',')
    for o in Parallel(n_jobs=4)(delayed(work)(T) for T in TT):print('\n'.join(o),flush=True)
