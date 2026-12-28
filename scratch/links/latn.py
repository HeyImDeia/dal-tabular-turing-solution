"""Size of the set of rows on which a table's number columns were standardised. Values are (raw - mean) / sd with raw on a grid, so x = d (k - k0) with integer k and k0 = (sum of k over the set) / N: N k0 must be an integer for every grid column. The grid (d, k0) is fitted by least squares on the distinct values (6 decimals).
usage: latn.py T,T|all [NMAX]"""
import sys,numpy as np
from src.data import TABLES,read_table
def grid(v):
    """step d, position k0 of zero, standard error of k0, largest residual (in steps), number of distinct values"""
    u=np.unique(np.round(v,6));u=u[np.isfinite(u)]
    if len(u)<8:return None
    c=u[np.argmin(abs(u-np.median(v)))];df=np.diff(u);d=np.median(np.sort(df[df>5e-6])[:max(3,len(df)//20)]);w=u-c
    d0=df[df>5e-6].min();best=None
    for d in(d0,):
        L=d*20;e=1e-6
        for _ in range(60):
            m=abs(w)<=L;k=np.rint(w[m]/d)
            if m.sum()>=4 and np.ptp(k)>0:
                A=np.c_[np.ones(m.sum()),k];b,*_=np.linalg.lstsq(A,w[m],rcond=None);r=w[m]-A@b
                if abs(r).max()>.2*d and abs(r).max()>3e-6:return None
                d=b[1];a=b[0]
            if m.all():break
            L*=1.6
        k=np.rint((w-a)/d);A=np.c_[np.ones(len(w)),k];b,*_=np.linalg.lstsq(A,w,rcond=None);r=w-A@b;a,d=b;cov=np.linalg.inv(A.T@A)*max(r.std(),2.9e-7)**2;k0=-(c+a)/d;g=np.array([-1/d,(c+a)/d**2]);return d,k0,np.sqrt(g@cov@g),abs(r).max()/d,len(u),r.std()
if __name__=='__main__':
    TT=TABLES if sys.argv[1]=='all' else sys.argv[1].split(',');NM=int(sys.argv[2]) if len(sys.argv)>2 else 30000
    for T in TT:
        t=read_table(T);y=np.asarray(t.y);R=t.x[y==0];G=[]
        for c in t.num:
            o=grid(R[c].to_numpy(float))
            if o and o[3]<.1 and o[2]*3000<.2:G.append((c,)+o)
        nv=int((y==0).sum());nt=int((y<0).sum())
        if len(G)<2:print(T,'columns with a grid',len(G),'of',len(t.num));continue
        N=np.arange(nv,NM);k0=np.array([g[2] for g in G]);se=np.array([g[3] for g in G]);z=N[:,None]*k0;f=abs(z-np.rint(z));s=np.sqrt((N[:,None]*se)**2+.004**2);u=np.minimum(s*np.sqrt(2*np.pi),1);l=(-.5*(f/s)**2-np.log(u)).sum(1);o=np.argsort(-l)[:4];print(f'{T} visible reals {nv} test {nt} grid columns {len(G)}/{len(t.num)} se of N k0 at 3000: {np.round(3000*se,3).tolist()} | best N',' ; '.join(f'{N[i]} (log ratio {l[i]:.1f}, off {np.round(f[i],3).tolist()})' for i in o))
