"""Fraction structure on the exact decimal grid (grids.pkl): values are whole numbers k of steps; for periods P (powers of ten and multiples such as 24, 12, 60, 7) and a zero m the share of rows with ((k - m) mod P) / P = p / q, q <= 12, within half a step, against chance.
usage: unit3.py [T,T|all] -> scratch/links/unit3.pkl (all): {(T, c): dict(P, m, share, chance, z)}"""
import sys,pickle,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from math import gcd
from joblib import Parallel,delayed
from src.data import TABLES,read_table
from scratch.links.grid3 import load
G=load()
FR=sorted({p/q for q in range(1,13) for p in range(q)});FR=np.array(FR)
def codes(T,c,v):
    g=G.get((T,c))
    if not g:return None
    return np.round((np.asarray(v,float)-g[1])/g[0]).astype(np.int64)
def score(k,P,m,uniq):
    r=((k-m)%P);t=np.unique(np.round(FR*P).astype(np.int64)%P);ok=np.isin(r,t);ch=min(1,len(t)/P);return ok.mean(),ch
def work(T):
    t=read_table(T);y=np.asarray(t.y);X=t.x[y==0];O={}
    for c in t.num:
        k=codes(T,c,X[c])
        if k is None:continue
        u,n=np.unique(k,return_counts=True);R=np.ptp(u);best=None
        # one vote per distinct value and at most three per value
        w=np.repeat(u,np.minimum(n,3))
        for base in(1,24,12,6,7,3,5,2,36):
            for j in range(0,9):
                P=base*10**j
                if P<300 or P>max(1.2*R,300) and j>3:continue
                if P>4*R:continue
                r=w%P;a,b=np.unique(r,return_counts=True)
                for m in a[np.argsort(-b)[:4]]:
                    s,ch=score(w,P,int(m),None);z=(s-ch)/np.sqrt(max(ch*(1-ch),.2/len(w))/len(w))
                    if best is None or z>best[0]:best=(z,P,int(m),s,ch)
        if best and best[0]>6:O[c]=dict(z=best[0],P=best[1],m=best[2],share=best[3],chance=best[4],levels=len(u),rows=len(k),R=int(R))
    return T,O
if __name__=='__main__':
    TT=TABLES if len(sys.argv)<2 or sys.argv[1]=='all' else sys.argv[1].split(',');D={}
    for T,O in Parallel(n_jobs=3)(delayed(work)(T) for T in TT):
        for c,d in sorted(O.items(),key=lambda z:-z[1]['z']):D[T,c]=d;print(f"{T} {c} period {d['P']} zero {d['m']} share {d['share']:.3f} chance {d['chance']:.3f} z {d['z']:.0f} | levels {d['levels']}/{d['rows']} range {d['R']}")
    if TT is TABLES:pickle.dump(D,open('scratch/links/unit3.pkl','wb'))
