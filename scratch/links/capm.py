"""Moment estimates of the rows per generator with error bars (last pass of post17.py, moment functions at the shares of an existing composition), as input for the count rule (capc.py). usage: capm.py PREFIX COMPOSITION OUT.npz   (PREFIX = scores of k3.sh, scratch/donorlink/vs/<PREFIX>_<T>.npz ; COMPOSITION = post10_<NAME>.npz) -> x_<T> (rows), V_<T> (covariance), kap"""
import sys,os,gc,time,numpy as np
PF,CO,OUT=sys.argv[1:4];sys.argv=['post17.py','check',PF];os.environ.setdefault('INF','1.5');assert not os.path.exists(OUT),OUT
from joblib import Parallel,delayed
from src.data import TABLES
from scratch.links import post17 as P
from scratch.links import post16 as M
C=np.load(f'scratch/donorlink/post10_{CO}.npz')['C'];t0=time.time()
def prep(i,T):
    z=dict(np.load(f'scratch/donorlink/vs/{PF}_{T}.npz'));n=int((z['y']<0).sum());a=P.build(z,None);l=P.lodds(a);del a;c=C[i,1:];th=np.maximum(c,P.FL)/n;a=P.build(z,np.r_[1-th.sum(),th]);del z
    for k in('Ft','Fr','PR'):a[k]=a[k].astype('f4')
    gc.collect();return T,n,a,l,c/n
if __name__=='__main__':
    A={};L={};X={};N={}
    for T,n,a,l,x in Parallel(n_jobs=int(os.environ.get('PJ','3')))(delayed(prep)(i,T) for i,T in enumerate(TABLES)):A[T],L[T],X[T],N[T]=a,l,x,n
    kap=P.tilt(A,L,X,list(TABLES))[1];O={'kap':kap}
    for T in TABLES:x,V=P.moments(A[T],L[T],kap,X[T]);O['x_'+T]=x*N[T];O['V_'+T]=V*N[T]**2;print(T,N[T],f'known {N[T]-M.EX[T]:.0f}' if T in M.EX else '','|',' '.join(f'{v:.0f}+-{s:.0f}' for v,s in zip(x*N[T],np.sqrt(np.diag(V))*N[T])),f'sum {x.sum()*N[T]:.0f}',flush=True)
    np.savez(OUT,**O);print('saved',OUT,f'{time.time()-t0:.0f}s')
