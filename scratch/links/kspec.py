"""Regularities of the grid codes of number columns: Fourier transform over the whole numbers k (distinct values). A peak at phi cycles per step with height h: about a share h of the values prefers one phase of the period 1/phi (last digits: phi = .1 .2 .5; unit conversions: any phi).
usage: kspec.py [T,T|all] -> scratch/links/kspec.pkl (all): {(T, c): [(phi, height, phase)]}"""
import sys,pickle,numpy as np,warnings;warnings.filterwarnings('ignore')
from fractions import Fraction
from joblib import Parallel,delayed
from src.data import TABLES,read_table
from scratch.links.unit3 import codes
def peaks(k,top=8,hmin=None):
    u,c=np.unique(k,return_counts=True);w=np.minimum(c,2).astype(np.float32);q=np.quantile(u,[.03,.25,.75,.97]);m=np.abs(u-np.median(u))<=max(4*(q[2]-q[1]),1.3*(q[3]-q[0]));u,w=u[m],w[m];n=w.sum()**2/(w**2).sum()
    if n<60 or np.ptp(u)<30:return []
    x=u-u.min();N=1<<int(np.ceil(np.log2(x.max()+1))+1);h=np.zeros(N,np.float32);h[x]=w;H=np.fft.rfft(h);A=np.abs(H)/w.sum();f=np.arange(len(A))/N;iq=max(q[2]-q[1],1)
    A[f<min(6/iq,.02)]=0;thr=hmin or max(1.45*np.sqrt(np.log(N/2)/n),.07);o=[]
    for _ in range(top):
        i=int(A.argmax());a=float(A[i])
        if a<thr:break
        # refine the frequency between the bins
        g=np.linspace(i-1,i+1,41)/N;z=np.array([np.abs((w*np.exp(-2j*np.pi*p*x)).sum()) for p in g]);p=float(g[z.argmax()]);ph=float(np.angle((w*np.exp(-2j*np.pi*p*x)).sum())/(2*np.pi));o.append((p,a,(-(ph)-p*u.min())%1.));A[max(0,i-6):i+7]=0
    return o
def name(p):
    for d in range(2,1001):
        f=Fraction(p).limit_denominator(d)
        if abs(float(f)-p)<2e-6 and f.denominator>1:return f'{f}'
    return f'{p:.6f}'
if __name__=='__main__':
    TT=TABLES if len(sys.argv)<2 or sys.argv[1]=='all' else sys.argv[1].split(',')
    def work(T):
        t=read_table(T);y=np.asarray(t.y);X=t.x[y==0];O={}
        for c in t.num:
            k=codes(T,c,X[c])
            if k is not None:
                p=peaks(k)
                if p:O[T,c]=p
        return O
    D={}
    for O in Parallel(n_jobs=2)(delayed(work)(T) for T in TT):
        D.update(O)
        for (T,c),p in O.items():print(f'{T} {c} | '+' '.join(f'{name(a)}:{h:.2f}' for a,h,_ in p),flush=True)
    if TT is TABLES:pickle.dump(D,open('scratch/links/kspec.pkl','wb'))
