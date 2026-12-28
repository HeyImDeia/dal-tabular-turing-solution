"""Table 4: f09 = j / n (four decimals) and f19 = entropy of k / n (natural log, three decimals) with the same hidden group size n; the count f08 guides n. Exact probabilities of the printed values (binomial counts around the shares of the reference reals), all n up to 700.
Inputs: coupling of f09, f19 and f08 (log ratio against independent columns), coupling of f09 and f19 alone, of each one with f08, how likely each printed value is at all against a smooth density, posterior mean of log n with and without f08 against the count.
usage: t04in.py check N ; t04in.py OUTDIR N,N"""
import sys,time;import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from scipy.stats import binom
from src.data import read_table
from src.split import split
from scratch.links.unit3 import codes
T='T04';NM=700
H=lambda p:-(np.where(p>0,p*np.log(np.maximum(p,1e-12)),0)+np.where(p<1,(1-p)*np.log(np.maximum(1-p,1e-12)),0))
class M:
    def __init__(s):
        t=read_table(T);R=t.x[np.asarray(t.y)==0];s.z={c:codes(T,c,R[c].to_numpy(float)).min() for c in('f08','f09','f19')};ref=t.x.iloc[np.sort(np.asarray(split(t).ref))];u,a,b=s.raw(ref)
        # shares behind the two columns (reference reals); entropy inverted to the smaller share
        g=np.linspace(0,.5,5001);p9=np.sort(a/1e4);p19=np.sort(np.interp(b/1e3,H(g),g));q=lambda v:v[np.linspace(0,len(v)-1,240).astype(int)];p9,p19=q(p9),q(p19)
        s.J=np.zeros((NM+1,10001),'f4');s.K=np.zeros((NM+1,695),'f4')
        for n in range(2,NM+1):
            j=np.arange(n+1);w=binom.pmf(j[:,None],n,p9[None]).mean(1);np.add.at(s.J[n],np.floor(j/n*1e4+.5).astype(int),w);w=binom.pmf(j[:,None],n,p19[None]).mean(1);np.add.at(s.K[n],np.round(H(j/n)*1e3).astype(int),w)
        # n given the count f08: first guess, then from the rows with a certain n (two rounds)
        s.ns=np.arange(NM+1);pr=lambda u:np.exp(-.5*((np.log(np.maximum(s.ns,1))[None]-np.log(1.25*u[:,None]+3))/.3)**2)*(s.ns[None]>=u[:,None]+2);W=pr(u)
        for _ in range(3):
            P=W*s.J[:,a].T*s.K[:,b].T;P/=np.maximum(P.sum(1,keepdims=True),1e-300);c=P.max(1)>.6;s.uu,s.rr=u[c],(P.argmax(1)[c]+1.)/(u[c]+3.);W=s.pn(u)
        s.p0=W.mean(0)+1e-7;s.p0/=s.p0.sum();s.m9=s.p0@s.J;s.m19=s.p0@s.K;f=lambda m,w:np.convolve(m,np.ones(2*w+1)/(2*w+1),'same')+1e-7;s.s9,s.s19=f(s.m9,120),f(s.m19,12)
    def raw(s,X):
        k={c:codes(T,c,X[c].to_numpy(float))-s.z[c] for c in('f08','f09','f19')};return k['f08'].astype(int).clip(0),k['f09'].astype(int).clip(0,10000),k['f19'].astype(int).clip(0,694)
    def pn(s,u):
        """distribution of n for a count u: ratios (n + 1) / (f08 + 3) of the certain rows with similar counts"""
        o=np.zeros((len(u),NM+1));U,i=np.unique(u,return_inverse=True);A=np.zeros((len(U),NM+1))
        for k,v in enumerate(U):
            w=np.exp(-.5*(np.log((v+3.)/(s.uu+3.))/.25)**2);n=s.rr*(v+3.)-1
            for d,q in((-1,.2),(0,.6),(1,.2)):np.add.at(A[k],np.clip(np.round(n+d*max(1,.03*v)),2,NM).astype(int),w*q)
            A[k]/=A[k].sum()
        o=A[i]*.98+.02/NM;o[:,:2]=0;return o
    def feats(s,X):
        u,a,b=s.raw(X);W=s.pn(u);J,K=s.J[:,a].T,s.K[:,b].T;e=1e-3;m9,m19=s.m9[a]+1e-9,s.m19[b]+1e-9;lg=lambda v:np.log((1-e)*v+e);f=lambda w:lg((w*J*K).sum(1)/m9/m19);full=f(W);two=f(s.p0[None]);c9=lg((W*J).sum(1)/m9);c19=lg((W*K).sum(1)/m19)
        Q=W*J*K+1e-300;Q0=s.p0[None]*J*K+1e-300;ln=np.log(np.maximum(s.ns,1));mn=lambda Q:(Q*ln).sum(1)/Q.sum(1);l,l0=mn(Q),mn(Q0);return np.column_stack([full,two,c9,c19,full-two,np.log(m9/s.s9[a]),np.log(m19/s.s19[b]),l-np.log(u+3.),l0-np.log(u+3.),l,Q.max(1)/Q.sum(1)]).astype('f4')
NAMES=['all three','f09 f19','f09 f08','f19 f08','all - two','f09 alone','f19 alone','n / f08','n / f08 blind','log n','certain']
if __name__=='__main__':
    m=M();from scratch.donorlink import rawrows
    if sys.argv[1]=='check':
        from sklearn.metrics import roc_auc_score as auc
        N=int(sys.argv[2]);t=read_table(T);f0=m.feats(t.x.iloc[np.sort(np.asarray(split(t).cal))]);X=pd.concat(rawrows.rows(T,N));g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'].astype(int) for r in range(4)]);f=m.feats(X)
        for j,nm in enumerate(NAMES):print('%-14s'%nm,'hold-out mean %5.2f'%f0[:,j].mean(),'| by g',' '.join('%5.2f'%f[g==q,j].mean() if (g==q).any() else '  .  ' for q in range(10)),'| AUC:',' '.join('%.3f'%auc(np.r_[np.ones(len(f0)),np.zeros((g==q).sum())],np.r_[f0[:,j],f[g==q,j]]) if (g==q).any() else '  .  ' for q in range(1,10)))
    else:
        O=Path(sys.argv[1]);O.mkdir(exist_ok=True)
        for N in sys.argv[2].split(','):
            if not (O/f'z{N}_{T}.npy').exists():np.save(O/f'z{N}_{T}.npy',np.concatenate([m.feats(x) for x in rawrows.rows(T,int(N))]).astype('f2'))
        print(T,'inputs',sys.argv[2])
