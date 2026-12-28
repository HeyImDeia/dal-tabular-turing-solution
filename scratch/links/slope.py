"""Exact lines a = alpha + beta b that hold in a part of the rows (any slope): slopes between random pairs of rows pile up at beta. Counted per narrow slope bin against the same count after shuffling one column; then the share of rows on the best line with that slope.
usage: slope.py [T,T|all]"""
import sys,numpy as np,warnings;warnings.filterwarnings('ignore')
from joblib import Parallel,delayed
from src.data import TABLES,read_table
from scratch.links.digits import grid2
M=600000;BW=.0015
def tolof(v):
    g=grid2(v);return (.51*g[0] if g is not None else .6e-6)
def share(a,b,be,ta,tb,ma,mb):
    r=a-be*b;e=ta+abs(be)*tb;w=ma&mb;r=np.sort(r[w]);
    if len(r)<50:return 0,0,0
    j=np.searchsorted(r,r+2*e,'right')-np.arange(len(r));i=int(j.argmax());c=r[i]+e;W=max(20*e,.02*(np.quantile(r,.8)-np.quantile(r,.2)));nb=((np.abs(r-c)<W).sum()-j[i])/(2*W/(2*e));return j[i]/len(r),nb/len(r),c
def work(T):
    t=read_table(T);y=np.asarray(t.y);X=t.x[y==0];C=[c for c in t.num if X[c].nunique()>40];V={c:X[c].to_numpy(float) for c in C};n=len(X);rg=np.random.default_rng(0);i,j=rg.integers(0,n,M),rg.integers(0,n,M);sh=rg.permutation(n);o=[];tol={c:tolof(V[c]) for c in C}
    fr={}
    for c in C:
        u,k=np.unique(np.round(V[c],5),return_counts=True);fr[c]=np.abs(V[c]-u[k.argmax()])>1e-4 if k.max()>.02*n else np.ones(n,bool)
    B=np.arange(-9,9+BW,BW)
    for x in range(len(C)):
        for z in range(x+1,len(C)):
            a,b=V[C[x]],V[C[z]];ta,tb=tol[C[x]],tol[C[z]];da=a[i]-a[j]
            def hist(bb,fb):
                db=bb[i]-bb[j];w=(np.abs(da)>250*ta)&(np.abs(db)>250*tb)&fr[C[x]][i]&fr[C[x]][j]&fb[i]&fb[j]
                if w.sum()<2000:
                    w=(np.abs(da)>25*ta)&(np.abs(db)>25*tb)&fr[C[x]][i]&fr[C[x]][j]&fb[i]&fb[j]
                s=da[w]/db[w];l=np.log(np.abs(s));return np.histogram(l[s>0],B)[0],np.histogram(l[s<0],B)[0],w.sum()
            h=hist(b,fr[C[z]]);s=hist(b[sh],fr[C[z]][sh])
            if h[2]<2000:continue
            for sg in(0,1):
                H,S=h[sg].astype(float),s[sg]*h[2]/max(s[2],1);loc=np.convolve(H,np.ones(61)/61,'same');e=np.maximum(np.maximum(loc,S),1.);q=(H-e)/np.sqrt(e)
                for k in np.argsort(-q)[:2]:
                    if q[k]<9 or H[k]<4*e[k]:continue
                    be0=np.exp(B[k]+BW/2)*(1 if sg==0 else -1);best=(0,0,0,0)
                    for f in np.linspace(-BW,BW,41):
                        r=share(a,b,be0*np.exp(f),ta,tb,fr[C[x]],fr[C[z]]);best=max(best,(r[0]-r[1],r[0],r[1],be0*np.exp(f)))
                    if best[1]>.012 and best[1]>5*best[2]+.004:o.append((best[0],f'{T} {C[x]} = {best[3]:.5f} * {C[z]} + c: share {best[1]:.3f} neighbours {best[2]:.4f} (slope bin {H[k]:.0f} against {e[k]:.0f}) steps {2*ta:.6f} {2*tb:.6f}'))
    o.sort(reverse=True);return [f'{T}: {len(C)} columns, {len(o)} lines']+[z for _,z in o[:9]]
if __name__=='__main__':
    TT=TABLES if len(sys.argv)<2 or sys.argv[1]=='all' else sys.argv[1].split(',')
    for o in Parallel(n_jobs=3)(delayed(work)(T) for T in TT):print('\n'.join(o),flush=True)
