"""Second-level inputs from the pooled in-context densities (icp.py), rows in cache order, together with the link features of lk.py. usage: lkp.py T N,N,.. [OUT=lk3] [PRE=igp] -> scratch/links/OUT/z<N>_<T>.npy"""
import sys,numpy as np,pandas as pd,time
from pathlib import Path
from scipy.special import logsumexp
from scratch.donorlink.evadda import order
D=Path('scratch/donorlink/dens');L=Path('scratch/links')
def feats(P,O):
    """P = pooled densities {0,1,2,4,5: rows x columns}, O = own ones for all sources"""
    s={g:v.sum(1) for g,v in P.items()};o={g:v.sum(1) for g,v in O.items()};A={**{g:o[g] for g in(3,6,7,8,9)},**s};f=[s[0]]+[A[g]-s[0] for g in range(1,10)]+[A[a]-A[b] for a,b in((1,2),(1,4),(1,5),(2,4),(2,5),(4,5),(1,7),(4,7),(5,7),(1,6),(4,6),(2,7))]+[s[0]-o[0],s[1]-o[1],s[2]-o[2],s[4]-o[4],s[5]-o[5]]
    Q=.5*np.column_stack([A[g] for g in range(10)]);Q=Q-logsumexp(Q,1,keepdims=True);f+=list(np.maximum(Q,-25).T);c=[P[0],P[1]-P[0],P[4]-P[0],P[5]-P[0],P[2]-P[0],P[1]-P[4]];return np.hstack([np.column_stack(f)]+c)
def load(d,T,r):z=np.load(D/d/f'{T}_{r}.npz');return {int(g):z['PC'][:,i].astype('f4') for i,g in enumerate(z['gs'])},z['sz'],z['ok']
if __name__=='__main__':
    T=sys.argv[1];OUT=L/(sys.argv[3] if len(sys.argv)>3 else 'lk3');PRE=sys.argv[4] if len(sys.argv)>4 else 'igp';OUT.mkdir(exist_ok=True);t0=time.time()
    for N in sys.argv[2].split(','):
        f=OUT/f'z{N}_{T}.npy'
        if f.exists():continue
        o=[]
        for r in range(4):
            hg=pd.read_parquet(f'scratch/donorlink/sim/halfz{N}/{T}_{r}.parquet')['__g'].to_numpy();P,sz,ok=load(f'{PRE}z{N}',T,r);O={}
            for d in('ig14','ig25','igs'):x,s2,k2=load(f'{d}z{N}',T,r);assert (s2==sz).all() and (k2==ok).all();O.update(x)
            od=order(sz,hg);w=od[ok[od]];F=feats(P,O)[w];g=np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'];assert len(g)==len(F);o.append(F)
        F=np.concatenate(o);K=np.load(L/'lk'/f'z{N}_{T}.npy');assert len(K)==len(F);X=np.hstack([K,F.astype('f2')]).astype('f2');assert np.isfinite(X).all();t=f.with_suffix('.tmp.npy');np.save(t,X);t.replace(f);print(T,N,X.shape,f'{time.time()-t0:.0f}s',flush=True)
