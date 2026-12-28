"""Composition of the test per table (rows per generator in this one test set), second version of post16.py for the scores of zc7.py.
New: the moment functions are the class probabilities with the estimated shares of the test as prior (three passes: equal shares -> first counts -> second counts -> final). With equal shares a row that is three times more likely under a generator than under the reals counts almost as much as a certain one; with 78 % reals in the test this adds noise. On simulated test sets of 12 tables the count error falls from 9.4 to 7.2 rows (rwtest.py).
Everything else as in post16.py: error = spread of the scores inside every generator plus spread between trained copies; counts sampled (Gibbs, parallel tempering) under the design facts (0 or 30..cap rows, 3 to 7 generators, number of real rows known exactly where exact.py found it, otherwise a synthetic share of .15 to .30); prior of the counts and of the number of generators learned over all tables; reals of the caches tilted towards unseen reals (kap from the hold-out reals and the known totals).
usage: post17.py NEWNAME PREFIX [tables] -> scratch/donorlink/post10_<NEWNAME>.npz (C expected rows, Q presence) ; post17.py check PREFIX = known totals only
Check on the 26 known totals: median error 1.9 rows (equal shares 4.6), rms z 1.5, therefore INF 1.5.
env INF (1.5, factor on the errors), SW 4000 sweeps, FL 12 (smallest number of rows of a generator in the prior of the moment functions), PJ 6 processes"""
import sys,os,numpy as np
os.environ.setdefault('INF','1.5')
from joblib import Parallel,delayed
from scratch.links import post16 as M
from src.data import TABLES
FL=float(os.environ.get('FL','12'));PF=sys.argv[2];rd=lambda T:dict(np.load(f'scratch/donorlink/vs/{PF}_{T}.npz'))
def rw(P,th):
    if th is None:return P.astype(float)
    Q=np.maximum(P.astype(float),1e-7)*th;return Q/Q.sum(-1,keepdims=True)
def build(z,th):
    """scores with the prior th -> the content of a zc6.py file: Fe test rows, Fr reals (reference reals, then hold-out reals), Sm means per generator, PR PG PC simulated rows"""
    y,nr=z['y'],int(z['nr']);Q=rw(z['Q'],th).mean(0);S=rw(z['S'],th);c=np.bincount(z['I'],minlength=nr)[:nr].astype(float);R=np.stack([np.bincount(z['I'],S[:,j],minlength=nr)[:nr] for j in range(10)],1);ok=c>0;Fr=np.concatenate([R[ok]/c[ok,None],Q[y==0]]);Z=rw(z['Z'],th).mean(1);return dict(y=y,Ft=Q,Fr=Fr,ho=np.r_[np.zeros(ok.sum(),bool),np.ones((y==0).sum(),bool)],Sm=np.array([Z[z['G']==g].mean(0) for g in range(1,10)]),PR=Z,PG=z['G'],PC=z['C'],xn=np.full(9,.025))
def lodds(a):p=a['Fr'][:,0];return np.clip(np.log(p+1e-6)-np.log(1-p+1e-6),-6,6)
def moments(a,l,kap,x0):
    """moment equation (post16.moments) with the mean of the reals tilted by exp(-kap x log odds at equal shares)"""
    ho=a['ho'];w=np.where(ho,1.,np.exp(-kap*(l-l[~ho].mean())));w[~ho]*=(~ho).sum()/w[~ho].sum();b=dict(a);b['Fr']=a['Fr']-a['Fr'].mean(0)+(w[:,None]*a['Fr']).sum(0)/w.sum();b['ho']=np.zeros(0,bool);return M.moments(b,x0=x0)
def tilt(A,L,X,TB):
    """kap from hold-out reals against reference reals and from the known totals, both at the current prior of the moment functions"""
    a_=b_=0
    for T in TB:l,ho=L[T],A[T]['ho'];p=A[T]['Fr'][:,0];d=p[ho].mean()-p[~ho].mean();s=-np.cov(l[~ho],p[~ho])[0,1];v=p.var()*(1/ho.sum()+1/(~ho).sum())+1e-12;a_+=s*d/v;b_+=s*s/v
    k0,s0=a_/b_,1/np.sqrt(b_);u=np.ones(9);R=[]
    for k in np.arange(0,.0801,.005):
        z=[]
        for T in TB:
            if T in M.EX:n=(A[T]['y']<0).sum();x,V=moments(A[T],L[T],k,X[T]);z.append((x.sum()*n-(n-M.EX[T]))/(n*np.sqrt(u@V@u)))
        z=np.array(z);R.append((np.minimum(z**2,9).sum()+((k-k0)/s0)**2 if len(z) else ((k-k0)/s0)**2,k,np.sqrt((z**2).mean()) if len(z) else 0,z.mean() if len(z) else 0,z))
    b=min(R,key=lambda v:v[0]);print(f'tilt from the hold-out reals {k0:.3f} +- {s0:.3f}; with {len(b[4])} known totals {b[1]:.3f} (rms z {b[2]:.2f} mean {b[3]:+.2f}; without tilt {R[0][2]:.2f} {R[0][3]:+.2f})',flush=True);return b
def fitprior(par,lk,D,sw,it,pool):
    """post16.fitprior with the tables side by side"""
    for z in range(it):
        S=dict(zip(D,pool(delayed(M.sample)(*D[T],par,lk,sw,i+1) for i,T in enumerate(D))));S={T:np.concatenate(v) for T,v in S.items()};c=np.concatenate([s.ravel() for T,s in S.items() if M.capn(D[T][2])>30]);p=c[c>0];rho=(p==30).mean()*.98+.01;best=M.slope(S,D);k=np.concatenate([(s>0).sum(1) for s in S.values()]);h=np.array([(k==j).mean() for j in range(10)])*len(D)+.1*((np.arange(10)>=3)&(np.arange(10)<=7));h/=h.sum();lk=np.log(h/M.CN+1e-300);par=(rho,best)
    print('number present',h[3:8].round(3),flush=True);return par,lk,S
if __name__=='__main__':
    TB=sys.argv[3].split(',') if len(sys.argv)>3 else [T for T in TABLES if os.path.exists(f'scratch/donorlink/vs/{PF}_{T}.npz')];NEW=sys.argv[1];f=f'scratch/donorlink/post10_{NEW}.npz';assert NEW=='check' or not os.path.exists(f),f
    Z={T:rd(T) for T in TB};N={T:int((Z[T]['y']<0).sum()) for T in TB};A={T:build(Z[T],None) for T in TB};L={T:lodds(A[T]) for T in TB};X={T:np.full(9,.025) for T in TB};par,lk=(.5,.5),M.LK0;pool=Parallel(n_jobs=int(os.environ.get('PJ','6')))
    for ps in range(3):
        kap=tilt(A,L,X,TB)[1];D={}
        for T in TB:x,V=moments(A[T],L[T],kap,X[T]);D[T]=(x,V,N[T],M.EX.get(T))
        par,lk,S=fitprior(par,lk,D,400,4 if ps<2 else 6,pool);print(f'pass {ps}: at the floor {par[0]:.3f} slope {par[1]:.1f}, mean error bar {np.mean([np.sqrt(np.diag(D[T][1])).mean()*N[T] for T in TB]):.2f} rows',flush=True)
        if ps==2:break
        for T in TB:c=S[T].mean(0);th=np.maximum(c,FL)/N[T];X[T]=c/N[T];A[T]=build(Z[T],np.r_[1-th.sum(),th])
    if NEW=='check':sys.exit()
    C=np.zeros((38,10));Q=np.zeros((38,9))
    AL=pool(delayed(M.sample)(*D[T],par,lk,M.SW,99+list(TABLES).index(T)) for T in TB)
    for T,R in zip(TB,AL):
        i=list(TABLES).index(T);s=np.concatenate(R);n=N[T];C[i,1:]=s.mean(0);C[i,0]=n-C[i,1:].sum();Q[i]=(s>0).mean(0);ch=np.array([(r>0).mean(0) for r in R]);x,V=D[T][:2];print(T,n,'|',' '.join(f'G{g+1} {C[i,g+1]:.0f}({Q[i,g]:.2f}) [{x[g]*n:.0f}+-{np.sqrt(V[g,g])*n:.0f}]' for g in range(9)),f'= {C[i,1:].sum():.0f} chains differ {np.ptp(ch,0).max():.2f}',flush=True)
    np.savez(f,C=C,Q=Q);print('expected present cells',Q.sum().round(1),'uncertain (.1-.9)',int(((Q>.1)&(Q<.9)).sum()))
