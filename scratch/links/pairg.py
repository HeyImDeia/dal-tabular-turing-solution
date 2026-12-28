"""Exact relations between two number columns as inputs (pairs, lines and zero points from lines.py). Two kinds of pairs:
 zero: a - a0 = rho (b - b0) with discrete rho. Inputs: log(number of different reference reals on the same line / number expected by chance), log(1 + number), rank of rho among the reference reals;
       if rho (or 1/rho, rho^2, 1/rho^2) is a whole number n times a unit: log-likelihood ratio of "n is whole within rounding", n itself, distance from whole in rounding units
 line: a = beta b + c in a part of the rows. Inputs: signed distance to the nearest of the lines in rounding units (clipped), its log-likelihood ratio
Second version: values snapped to the exact decimal grids (grids.pkl), no rank inputs (they let the trees memorise the training reals). Third version: rows without a point of their own among the reference rows count one row less (see cnt).
usage: pairg.py show T,T|all ; pairg.py check T,T N ; pairg.py OUTDIR T,T|all N,N,.. [threads] -> OUTDIR/z<N>_<T>.npy"""
import os,sys,pickle,time;import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from numba import njit
from src.data import TABLES,read_table
from src.split import split
from scratch.links.lines import snap
@njit(fastmath=True,nogil=True)
def cnt(a,b,A,B,ta,tb,wide):
    """number of reference points on the line through the zero point and the row (m) and in a band `wide` times as broad (w), without the row's own point. A visible real does not count itself and a simulated copy not its source, but a test row has no point of its own among the reference rows: one is taken away there too, always on lines with 26 or more points, never below 7, in between with rising probability (a fixed number per row, no random numbers), because on rare lines the count without correction is right. Otherwise a line that many rows share gives training reals M - 1 and unseen reals M, and the models learn that M means synthetic (found Dec 25 in T11, T02, T05, T20, T28 and others: pairg_v2.py)"""
    N=len(a);m=np.zeros(N);w=np.zeros(N);n=len(A)
    for q in range(N):
        x=a[q];z=b[q];ax=abs(x);az=abs(z);c0=1.05*(ta*az+tb*ax);k=0;l=0;own=False
        for i in range(n):
            d=abs(x*B[i]-z*A[i]);e=c0+1.05*(ta*abs(B[i])+tb*abs(A[i]))
            if d<=wide*e:
                if abs(x-A[i])<=1.1*ta and abs(z-B[i])<=1.1*tb:own=True;continue
                l+=1
                if d<=e:k+=1
        if not own and k>6 and ((int(round(x/ta))*7919+int(round(z/tb))*104729)%1000+.5)/1000<(k-6)/20:k-=1;l-=1
        m[q]=k;w[q]=l
    return m,w
def unit(r,tol,wt):
    """largest unit u with r / u whole within rounding for almost all rows; tol = rounding error of r"""
    ok=np.isfinite(r)&(tol<np.abs(r)*.02);r,tol=np.abs(r[ok]),tol[ok]
    if len(r)<60:return None
    v=np.sort(r);best=None;C=set()
    # candidates: frequent values divided by 1..40
    h=np.round(np.log(r),3);u,c=np.unique(h,return_counts=True)
    for k in np.argsort(-c)[:6]:
        x=np.median(r[h==u[k]])
        for n in range(1,41):C.add(x/n)
    for u0 in sorted(C,reverse=True):
        t=1.2*tol/u0;ch=np.minimum(1,2*t)
        if ch.mean()>.35:continue
        for it in range(3):
            n=np.round(r/u0);e=np.abs(r/u0-n);g=(e<np.maximum(1.5*t,.03))&(n>0)&(n<60)
            if g.sum()<30:break
            u0=np.sum(r[g]*n[g]/tol[g]**2)/np.sum(n[g]**2/tol[g]**2)
        n=np.round(r/u0);on=(np.abs(r/u0-n)<=1.2*tol/u0)&(n>0);s=on.mean();c_=np.minimum(1,2.4*tol/u0).mean()
        if s>.9 and s>c_+.35:return u0,s,c_
        if s>.6 and s>2.5*c_ and (best is None or s-c_>best[1]-best[2]+.05):best=(u0,s,c_)
    return best
class Pair:
    def __init__(s,d,R,T):
        s.T=T;s.a,s.b,s.ta,s.tb,s.single,s.d=d['a'],d['b'],d['ta'],d['tb'],d['single'],d;s.kind=None;A,B=snap(T,s.a,R[s.a])[0],snap(T,s.b,R[s.b])[0];s.u=None
        if not s.single and d['strong']>=.05 and d['ratio']>=2:
            s.kind='zero';P=np.unique(np.round(np.c_[A,B],6),axis=0);s.A,s.B=P[:,0]-d['a0'],P[:,1]-d['b0'];z=np.abs(s.B)>5*s.tb;s.rk=np.sort(np.arctan2(s.A[z],s.B[z]))
            x,y=A-d['a0'],B-d['b0'];w=(np.abs(x)>8*s.ta)&(np.abs(y)>8*s.tb);x,y=x[w],y[w];rel=s.ta/np.abs(x)+s.tb/np.abs(y);o=[]
            for nm,r,f in(('r',x/y,1),('1/r',y/x,1),('r2',(x/y)**2,2),('1/r2',(y/x)**2,2)):
                q=unit(r,f*np.abs(r)*rel,None)
                if q:o.append((q[1]-q[2]+(.1 if q[1]>.9 else 0),nm,f,*q))
            if o:s.u=max(o)
        L=[l for l in d['lines'] if l[2]>=.03]
        if s.single and L:s.kind='line';s.L=L;s.sh=min(.98,sum(l[2] for l in L))
    def F(s,X):
        a,b=snap(s.T,s.a,X[s.a])[0],snap(s.T,s.b,X[s.b])[0];d=s.d
        if s.kind=='line':
            e=np.stack([(a-l[0]*b-l[1])/(s.ta+abs(l[0])*s.tb) for l in s.L],1);k=np.abs(e).argmin(1);e=e[np.arange(len(e)),k];nb=np.array([max(l[3],1e-4) for l in s.L])[k];sh=np.array([l[2] for l in s.L])[k];on=np.abs(e)<=1.1;return np.stack([np.clip(e,-30,30),np.where(on,np.log(sh/nb),np.log(1-s.sh+.02))],1)
        x,y=a-d['a0'],b-d['b0'];m,w=cnt(x,y,s.A,s.B,s.ta,s.tb,20.);e=(w-m)/19;o=[np.log((m+.3)/(e+.3)),np.log1p(m)]
        if s.u:
            _,nm,f,u,sh,ch=s.u;rel=s.ta/np.maximum(np.abs(x),s.ta)+s.tb/np.maximum(np.abs(y),s.tb);r=np.abs(x)/np.maximum(np.abs(y),1e-9);r={'r':r,'1/r':1/np.maximum(r,1e-9),'r2':r*r,'1/r2':1/np.maximum(r*r,1e-12)}[nm]/u;t=1.2*f*r*rel;n=np.round(r);c=np.clip(2*t,1e-6,1);on=(np.abs(r-n)<=t)&(n>0);o+=[np.where(on,np.log(sh/c),np.log((1-sh+.004)/(1-np.minimum(c,.99)+.004))),np.clip(r,0,3e4),np.clip((r-n)/np.maximum(t,1e-9),-30,30)]
        return np.stack(o,1)
def pairs(T,R):
    f=Path(f'scratch/links/lines/{T}.pkl')
    if not f.exists():return []
    P=[Pair(d,R,T) for d in pickle.load(open(f,'rb'))];P=[p for p in P if p.kind];P.sort(key=lambda p:-(p.d.get('strong',0) if p.kind=='zero' else p.sh*.5));return P[:12]
def feats(P,X):
    f=[p.F(X) for p in P];llr=np.stack([(z[:,2] if (p.kind=='zero' and p.u) else z[:,0] if p.kind=='zero' else z[:,1]) for p,z in zip(P,f)],1);return np.column_stack(f+[llr.sum(1),llr.max(1),llr.min(1)])
def ref(T):t=read_table(T);y=np.asarray(t.y);s=split(t);r=np.zeros(len(y),bool);r[np.asarray(s.ref)]=True;q=np.zeros(len(y),bool);q[np.asarray(s.query)]=True;return t,y,r,q
if __name__=='__main__':
    from joblib import Parallel,delayed
    TS=TABLES if sys.argv[2]=='all' else sys.argv[2].split(',')
    if sys.argv[1]=='show':
        for T in TS:
            t,y,r,q=ref(T);P=pairs(T,t.x[r]);print(T,len(P),'pairs |',' ; '.join(f"{p.a}/{p.b} {p.kind}"+(f" linked {p.d['strong']:.2f}"+(f" WHOLE {p.u[1]} unit {p.u[3]:.5f} share {p.u[4]:.3f} chance {p.u[5]:.3f}" if p.u else '') if p.kind=='zero' else f" {p.sh:.2f}") for p in P),flush=True)
        sys.exit()
    from scratch.donorlink import rawrows
    au=lambda a,b:(lambda r:(r[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(pd.Series(np.r_[a,b]).rank().to_numpy())
    if sys.argv[1]=='check':
        N=int(sys.argv[3])
        for T in TS:
            t,y,r,q=ref(T);P=pairs(T,t.x[r]);X=pd.concat(rawrows.rows(T,N),ignore_index=True);g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{k}.npz',allow_pickle=True)['g'].astype(int) for k in range(4)]);F=feats(P,X)[:,-3];H=feats(P,t.x[q&(y==0)])[:,-3];print(T,len(P),'pairs, sum of the log ratios: hold-out reals above G1..G9',' '.join(f'{au(H,F[g==k]):.3f}' if (g==k).any() else '.' for k in range(1,10)),'| cached reals',f'{au(H,F[g==0]):.3f}',flush=True)
        sys.exit()
    D=Path(sys.argv[1]);D.mkdir(exist_ok=True,parents=True);t0=time.time();NS=sys.argv[3].split(',')
    def one(T,N):
        f=D/f'z{N}_{T}.npy'
        if f.exists():return
        t,y,r,q=ref(T);P=pairs(T,t.x[r])
        if not P:return f'{T} no pairs'
        F=np.concatenate([feats(P,x) for x in rawrows.rows(T,int(N))]);np.save(f.with_suffix('.tmp.npy'),np.clip(F,-6e4,6e4).astype('f2'));f.with_suffix('.tmp.npy').replace(f);return f'{T} {N} {F.shape} {time.time()-t0:.0f}s'
    for o in Parallel(n_jobs=int(sys.argv[4]) if len(sys.argv)>4 else 4)(delayed(one)(T,N) for T in TS for N in NS):
        if o:print(o,flush=True)
