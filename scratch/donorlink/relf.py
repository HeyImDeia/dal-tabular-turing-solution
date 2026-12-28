"""Pairwise exact relations found automatically on the reference reals of each table (no labels, no test rows): columns that are equal (or differ by one constant) in many records, order constraints a<=f*b+s that are attained, and residue classes.
Linear equalities survive SMOTE interpolation and same-block copying and are destroyed by every generator that draws columns separately, so the pattern of kept and broken relations says which columns were generated together.
relations(t, ref) -> list; relfeats(t, ref, x) -> DataFrame. Script: rates per simulated generator next to labelled rows. usage: relf.py [tables]"""
import sys,itertools,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from functools import lru_cache
from src.data import TABLES,read_table
from src.split import split
from src.features.lattice import estimate
FS=(1,10,.1);_R={}
def few(z):u,c=np.unique(z,return_counts=True);j=c.argmax();return c[j]/len(z),u[j]
def relations(t,ref):
    if t.name in _R:return _R[t.name]
    G,U,o={},{},[];r=np.random.default_rng(0);p=r.permutation(len(ref))
    for c in t.num:
        x=t.x[c].to_numpy(float);g=estimate(x[ref])
        if g.support>=.95:d,_=g.decode(x[ref]);G[c]=(g,d.min());U[c]=d-d.min()
    K=list(U);done={}
    for a,b in itertools.permutations(K,2):
        for f in FS:
            if f!=1 and min(len(np.unique(U[a])),len(np.unique(U[b])))<30:continue
            d=np.round(U[a]-f*U[b]);d2=np.round(U[a][p]-f*U[b]);sh,md=few(d);s2,_=few(d2);base=max(few(U[a])[0],few(U[b])[0]);mx=d.max();hit=(d>=mx-(0 if f==1 else 1)).mean();vi=(d2>mx).mean()
            eq=sh>.2 and sh>2.5*s2 and sh>1.4*base;od=hit*len(d)>=12 and hit>=.008 and vi>.12
            if eq or od:
                s=mx if od else md;sc=max(sh if eq else 0,min(1,hit*4)*vi*2);key=tuple(sorted((a,b)))
                if key not in done or sc>done[key][0]:done[key]=(sc,a,b,f,float(s),float((d==s).mean()),float(vi if od else 0))
    L=sorted(done.values(),reverse=True)[:14];E=[]
    for c in K:
        for md in(1000,100,50,20,10,5,2):
            q=np.bincount((U[c]%md).astype(int),minlength=md)/len(ref)
            if len(np.unique(U[c]))>=10 and U[c].max()>=3*md and q.max()>max(.88,1.3/md) :E.append((c,md,int(q.argmax()),float(q.max())));break
    _R[t.name]=(G,L,E);return _R[t.name]
def relfeats(t,ref,x):
    G,L,E=relations(t,ref);o={};U={}
    for c in {z for r in L for z in r[1:3]}|{e[0] for e in E}:g,m=G[c];d,_=g.decode(x[c].to_numpy(float));U[c]=d-m
    n0=np.zeros(len(x));nv=np.zeros(len(x))
    for sc,a,b,f,s,sh,vi in L:
        d=np.round(U[a]-f*U[b])-s;o[f'd_{a}_{b}']=np.sign(d)*np.minimum(np.log1p(np.abs(d)),14)
        if sh>.05:o[f'z_{a}_{b}']=(np.abs(d)<=(0 if f==1 else 1)).astype(float);n0+=o[f'z_{a}_{b}']
        if vi:nv+=d>0
    if n0.any():o['nzero']=n0
    if nv.any():o['nviol']=nv
    for c,md,q,_ in E:o[f'res_{c}']=((U[c]%md)!=q).astype(float)
    return pd.DataFrame(o,index=x.index)
if __name__=='__main__':
    from scratch.donorlink.pools import frame
    from joblib import Parallel,delayed
    def one(n):
        t=read_table(n);s=split(t);sr=np.sort(s.ref);cols=list(t.x.columns);ref=t.x.iloc[sr].reset_index(drop=True);G,L,E=relations(t,sr);S={0:t.x.iloc[np.setdiff1d(np.flatnonzero(t.y==0),s.ref)]}
        for g in range(1,10):f=frame(n,g,cols,ref,list(t.num));S[g]=f.sample(min(len(f),800),random_state=0)[cols]
        S.update({f'lab{g}':t.x[t.y==g] for g in range(1,10) if (t.y==g).any()});Z=pd.DataFrame({k:relfeats(t,sr,v).pipe(lambda q:q[[c for c in q if c[0] in'znr']]).mean() for k,v in S.items()});return n,L,E,Z
    for n,L,E,Z in Parallel(n_jobs=9)(delayed(one)(n) for n in (sys.argv[1].split(',') if len(sys.argv)>1 else TABLES)):
        print('=====',n,' '.join(f'{a}<={f}*{b}+{s:.0f}[at {sh:.2f} viol {vi:.2f}]' if vi else f'{a}={f}*{b}+{s:.0f}[{sh:.2f}]' for _,a,b,f,s,sh,vi in L),'| residues',E);print(Z.round(2).to_string())
