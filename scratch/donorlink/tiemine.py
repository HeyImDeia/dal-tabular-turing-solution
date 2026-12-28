"""Fifth search: does fixing column b make exact ties of column a much more frequent (hidden integer structure of any form)? Pairs and triples; reference reals only. For each enriched pair the typical step of a within groups of equal b is printed for a few values of b.
usage: tiemine.py [tables]"""
import sys,itertools,warnings;warnings.filterwarnings('ignore')
import numpy as np
from joblib import Parallel,delayed
from src.data import TABLES,read_table
from src.split import split
from src.features.lattice import estimate
def ties(a,g):
    """share of within-group pairs with equal a"""
    o=np.lexsort((a,g));g,a=g[o],a[o];_,s,c=np.unique(g,return_index=True,return_counts=True);tot=(c*(c-1)/2).sum();k=g.astype(np.int64)*(a.max()+1)+a;_,cc=np.unique(k,return_counts=True);return (cc*(cc-1)/2).sum(),tot
def step(v):
    """largest step (in lattice units of a) such that all differences of v are multiples up to rounding"""
    u=np.unique(v);d=np.diff(u);d=d[d>1]
    if len(u)<4 or not len(d):return np.nan
    D=(u-u[0])[1:];best=1.
    for j in range(1,7):
        a0=d.min()/j
        for _ in range(6):k=np.rint(D/a0);a0=(D*k).sum()/(k*k).sum() if (k>0).any() else a0
        if a0<2.5:break
        if np.abs(D-a0*np.rint(D/a0)).max()<=1.2:best=a0;break
    return best
def one(n):
    t=read_table(n);s=split(t);ref=np.sort(s.ref);U,out={},[]
    for c in t.num:
        x=t.x[c].to_numpy(float);g=estimate(x[ref])
        if g.support>=.95 and len(np.unique(x[ref]))>=6:d,_=g.decode(x[ref]);U[c]=(d-d.min()).astype(np.int64)
    K=list(U);r=np.random.default_rng(0)
    for a in K:
        if len(np.unique(U[a]))<80:continue
        base=ties(U[a],np.zeros(len(ref),np.int64));p0=base[0]/base[1]
        for b in K:
            if a==b:continue
            h,tot=ties(U[a],U[b]);
            if tot<200:continue
            p=h/tot
            if h>=25 and p>3*p0+.004:
                vals,cnt=np.unique(U[b],return_counts=True);big=vals[np.argsort(-cnt)[:60]];st=[(int(v),round(float(step(U[a][U[b]==v])),2)) for v in np.sort(big)[::6] if (U[b]==v).sum()>=6];hs=[ties(U[a],U[b][r.permutation(len(ref))])[0]/tot for _ in range(2)]
                out.append((p/(p0+.002),f'{n} {a} | {b}: ties {p:.3f} (all rows {p0:.4f}, shuffled {np.mean(hs):.4f}) pairs {tot:.0f}; steps of {a} at {b}=v: {st}'))
    return n,[q for _,q in sorted(out,reverse=True)[:18]]
if __name__=='__main__':
    TB=sys.argv[1].split(',') if len(sys.argv)>1 else list(TABLES)
    for n,o in Parallel(n_jobs=10,return_as='generator_unordered')(delayed(one)(n) for n in TB):print('=====',n,len(o),flush=True);[print(z,flush=True) for z in o]
