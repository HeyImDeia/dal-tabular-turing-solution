"""last digits: residues of the grid codes of a number column (also columns whose grid latt.grid misses), reals against simulated rows of every generator: total variation above chance and the log-likelihood gain per row"""
import sys,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from joblib import Parallel,delayed
from src.data import TABLES,read_table
from scratch.donorlink.latt import grid
def refit(v,s,o,lims=(200,2000,2e4,2e5,1e9)):
    """step and zero of a grid refined over growing ranges around the median"""
    m=np.median(v);o=o+np.round((m-o)/s)*s;d=v-o
    for L in lims:
        w=np.abs(d)<=L*s;k=np.round(d[w]/s)
        if len(np.unique(k))<5:continue
        A=np.c_[k,np.ones(len(k))];c,_,_,_=np.linalg.lstsq(A,d[w],rcond=None);r=d[w]-A@c;ok=np.abs(r)<3e-6
        if ok.mean()<.5:return None
        if ok.sum()>5:c,_,_,_=np.linalg.lstsq(A[ok],d[w][ok],rcond=None)
        s=c[0];d=d-c[1];o=o+c[1]
    k=np.round(d/s);return s,o,(np.abs(d-k*s)<2.6e-6).mean()
def grid2(v,need=.985):
    """like latt.grid, but on windows of the values, then extended to all of them"""
    g=grid(v)
    if g is not None:return g[0],g[1],1.
    B=None
    for lo,hi in((.02,.98),(.05,.95),(.1,.9),(.1,1),(0,.9),(.3,1),(0,.7),(.5,1),(0,.5),(.7,1),(0,.3)):
        a,b=np.quantile(v,lo),np.quantile(v,hi);w=v[(v>=a)&(v<=b)]
        if len(np.unique(w))<25:continue
        g=grid(w)
        if g is None or g[0]<2.4e-5:continue
        r=refit(v,*g)
        if r and r[2]>=need and (B is None or r[0]>B[0]):B=r
    return B
if __name__=='__main__':
    def work(T):
        t=read_table(T);y=np.asarray(t.y);X=t.x[y==0];o=[]
        for c in t.num:
            v=X[c].to_numpy(float)
            if grid(v) is not None:continue
            g=grid2(v)
            if g is None:continue
            k=np.round((v-g[1])/g[0]).astype(np.int64);k-=k.min();u=len(np.unique(k));r=[]
            for m in(2,4,5,8,10,20,25,50,100,1000):
                h=np.bincount(k%m,minlength=m);e=len(k)/m;z=((h-e)**2/e).sum();z=(z-(m-1))/np.sqrt(2*(m-1));r.append(f'{m}:{z:.0f}({h.max()/len(k)*m:.1f}x)')
            o.append(f'{T} {c} step {g[0]:.6f} on grid {g[2]:.4f} levels {u}/{len(k)} range {k.max()} | z of residues mod '+' '.join(r))
        return o
    for o in Parallel(n_jobs=4)(delayed(work)(T) for T in (sys.argv[1].split(',') if len(sys.argv)>1 else TABLES)):
        if o:print('\n'.join(o),flush=True)
