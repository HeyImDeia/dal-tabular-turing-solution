"""Exact relations a = a0 + beta (b - b0) f(v) with a count v (visible whole-number column + unknown offset, or the hidden group size of hid3.py) and f = sqrt, 1/sqrt, 1/v (the plain product is in trip.py). For given f(v) this is linear in (f, b f): robust fit, share of rows within rounding against the residuals next to it.
usage: powr.py T,T|all [jobs] -> scratch/links/powr/<T>.pkl"""
import sys,pickle,numpy as np,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from joblib import Parallel,delayed
from src.data import TABLES
from scratch.links.hid3 import *
from scratch.links.lines import snap
FS={'sqrt':np.sqrt,'1/sqrt':lambda v:1/np.sqrt(v),'1/v':lambda v:1/v,'v':lambda v:v+0.}
def fit3(A,b,it=14):
    w=np.ones(len(b))
    for k in range(it):
        s=np.sqrt(w);x=np.linalg.lstsq(A*s[:,None],b*s,rcond=None)[0];r=np.abs(b-A@x);e=max(2e-6,np.median(r)*.6**min(k/3,20));w=1/np.maximum(r,e)**1.5;w/=w.max()
    return x
def counts(T,R,D):
    """count vectors: name -> (values, offsets)"""
    o={}
    for i,(g,M) in enumerate(D['groups']):
        L,E,B,W,H=run(T,R,g,M);o[f'n{i}']=(np.where(np.log(L)>2.5,B,0).astype(np.int64),(0,-1,1))
    for c in D['cnt']:k=codes(T,c,R[c]);o[c]=((k-D['cnt'][c]).astype(np.int64),range(0,13))
    return o
def work(T):
    t,y,r,q=ref(T);X=t.x[r].reset_index(drop=True);R=X.sample(min(len(X),900),random_state=2).reset_index(drop=True);D=table(T);D['cnt']={};C=[c for c in t.num if R[c].nunique()>25];S={c:snap(T,c,R[c]) for c in C};out=[]
    for c in t.num:
        k=codes(T,c,X[c])
        if k is None:continue
        k=k-k.min()
        if len(np.unique(k))>=8 and np.quantile(k,.9)<4000 and np.ptp(k)<3e5 and np.median(k)<1500:D['cnt'][c]=int(codes(T,c,X[c]).min())
    N=counts(T,R,D)
    for a in C:
        va,ta=S[a];solo={}
        # the count alone (b = None)
        u,k=np.unique(np.round(va,5),return_counts=True);ma=np.abs(va-u[k.argmax()])>1e-4 if k.max()>.08*len(va) else np.ones(len(va),bool)
        for c,(n,J) in N.items():
            if c==a:continue
            for f,fn in FS.items():
                if f=='v' and c[0]!='n':continue
                best=None
                for j in J:
                    v=n+j;m=ma&(v>0)&((n>0) if c[0]=='n' else True)
                    if m.sum()<200:continue
                    F=fn(v[m].astype(float));A=np.column_stack([np.ones(m.sum()),F]);x=fit3(A,va[m]);R_=np.abs(va[m]-A@x);h=(R_<=1.2*ta).mean();w=(R_<=12*ta).mean();ch=max((w-h)/9,1e-4)
                    if best is None or h-ch>best[0]:best=(h-ch,h,ch,j,[float(x[0]),float(x[1]),0.],float(m.mean()))
                if best:
                    solo[c]=max(solo.get(c,0),best[1])
                    if best[1]>.12 and best[1]>4*best[2]:out.append((best[0],a,None,c,f,best[3],best[1],best[2],0.,best[4],best[5]))
        for b in C:
            if a==b:continue
            vb,tb=S[b];mo=lambda v:(lambda u,k:np.abs(v-u[k.argmax()])>1e-4 if k.max()>.08*len(v) else np.ones(len(v),bool))(*np.unique(np.round(v,5),return_counts=True));m0=mo(va)&mo(vb)
            for c,(n,J) in N.items():
                if c in(a,b):continue
                for f,fn in FS.items():
                    if f=='v' and c[0]!='n':continue
                    best=None
                    for j in J:
                        v=n+j;m=m0&(v>0)&((n>0) if c[0]=='n' else True)
                        if m.sum()<200:continue
                        F=fn(v[m].astype(float));A=np.column_stack([np.ones(m.sum()),F,vb[m]*F]);x=fit3(A,va[m]);R_=np.abs(va[m]-A@x);e=ta+np.abs(x[2]*F)*tb;h=(R_<=1.2*e).mean();w=(R_<=12*e).mean();ch=max((w-h)/9,1e-4)
                        if best is None or h-ch>best[0]:best=(h-ch,h,ch,j,x.tolist(),float(m.mean()))
                    if best and best[1]>.1 and best[1]>4*best[2]:
                        # the count must matter
                        A=np.column_stack([np.ones(len(va)),vb,vb*vb]);x=fit3(A,va);h0=(np.abs(va-A@x)<=1.2*(ta+np.abs(x[1]+2*x[2]*vb)*tb)).mean()
                        if best[1]>max(h0,solo.get(c,0))+.08:out.append((best[0],a,b,c,f,best[3],best[1],best[2],h0,best[4],best[5]))
    out.sort(key=lambda z:-z[0]);P=Path('scratch/links/powr');P.mkdir(exist_ok=True);pickle.dump(dict(rel=out,cnt=D['cnt']),open(P/f'{T}.pkl','wb'));return T,out,list(D['cnt'])
if __name__=='__main__':
    for T,o,c in Parallel(n_jobs=int(sys.argv[2]) if len(sys.argv)>2 else 3)(delayed(work)(T) for T in (TABLES if sys.argv[1]=='all' else sys.argv[1].split(','))):
        print(T,'counts',','.join(c),'|',len(o),'relations',flush=True)
        for z in o[:7]:print(f'   {T} {z[1]} ~ {z[2]} * {z[4]}({z[3]}{z[5]:+d}): within rounding {z[6]:.3f} (next to it {z[7]:.3f}, without the count {z[8]:.3f}) of {z[10]:.2f} rows | {np.round(z[9],5).tolist()}',flush=True)
