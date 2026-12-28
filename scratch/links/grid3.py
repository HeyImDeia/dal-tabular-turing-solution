"""Decimal grid of every number column (all 38 tables), also steps down to two millionths, found with a Fourier transform of the distinct visible real values and refined by least squares. Every value is then a whole number k = (x - zero) / step.
usage: grid3.py  -> scratch/links/grids.pkl : {(T, c): (step, zero, share on the grid, distinct values)}"""
import sys,pickle,numpy as np,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
F=Path('scratch/links/grids.pkl')
def refine(v,s,o):
    """least squares over growing ranges around the median; v distinct values with six decimals"""
    m=np.median(v);o=o+np.round((m-o)/s)*s;d=v-o
    for L in (300,3e3,3e4,3e5,3e6,1e12):
        w=np.abs(d)<=L*s
        if w.sum()<12:continue
        k=np.round(d[w]/s);r=d[w]-k*s;ok=np.abs(r-np.median(r))<min(.3*s,2.5e-6)
        if ok.sum()<8 or len(np.unique(k[ok]))<4:continue
        A=np.c_[k[ok],np.ones(ok.sum())];c=np.linalg.lstsq(A,d[w][ok],rcond=None)[0];s=c[0];o+=c[1];d=v-o
    r=d-np.round(d/s)*s;return s,o,float((np.abs(r)<np.minimum(1.2e-6,.45*s)).mean())
def grid3(v):
    v=np.unique(np.round(v,6));n=len(v)
    if n<4:return None
    from scratch.donorlink.latt import grid
    g=grid(v)
    if g is not None and g[0]>4e-5:
        s,o,h=refine(v,*g)
        if h>.97:return s,o,h,n
    q=np.quantile(v,[.02,.25,.75,.98]);w=max(4*(q[2]-q[1]),1.2*(q[3]-q[0]),.05);u=v[np.abs(v-np.median(v))<min(w,12)]
    x=np.round((u-u.min())*1e6).astype(np.int64);L=int(x.max())+1;N=1<<int(np.ceil(np.log2(max(L,4096)))+1);h=np.zeros(N,np.float32);h[x]=1;H=np.fft.rfft(h);A=np.abs(H)/len(u);f=np.arange(len(A));S=N/np.maximum(f,1);ex=np.exp(-2*np.pi**2*(.2887/np.maximum(S,.5))**2);R=A/np.maximum(ex,1e-9);R[S>120000]=0;R[S<2.05]=0;chance=np.sqrt(np.log(N/2)/len(u))
    best=None
    for k in np.flatnonzero((R>.9)&(A>max(.55,2.2*chance))):
        # local maximum, largest step first
        if A[k]<A[max(0,k-1):k+2].max():continue
        s0=S[k]*1e-6;o0=u.min()+(-np.angle(H[k])/(2*np.pi))*s0
        s,o,sh=refine(v,s0,o0)
        if sh>.97:return s,o,sh,n
        if best is None or sh>best[2]:best=(s,o,sh,n)
        if k>200 and best is not None and best[2]<.5 and S[k]<2.3:break
    return best if best and best[2]>.9 else None
def load():return pickle.load(open(F,'rb'))
if __name__=='__main__':
    from joblib import Parallel,delayed
    from src.data import TABLES,read_table
    def work(T):t=read_table(T);y=np.asarray(t.y);X=t.x[y==0];return {(T,c):grid3(X[c].to_numpy(float)) for c in t.num}
    G={}
    for d in Parallel(n_jobs=3)(delayed(work)(T) for T in TABLES):G.update(d)
    pickle.dump(G,open(F,'wb'));bad=[k for k,v in G.items() if v is None];print(len(G),'columns, without a grid:',len(bad),' '.join(f'{t}.{c}' for t,c in bad));print('share below .995:',' '.join(f'{t}.{c}:{v[2]:.3f}' for (t,c),v in G.items() if v and v[2]<.995));s=np.array([v[0] for v in G.values() if v]);print('steps in millionths: quantiles',np.quantile(s*1e6,[0,.05,.1,.2,.3,.5,.7,.9]).round(2).tolist())
