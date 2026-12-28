"""Summary columns of the per-generator in-context densities (icga.py, icgs.py) in the layout of kde1.py for addk.py. S_g = sum over columns of log p_g(x_j|rest)/marginal.
k: S_g - S_0 for the nine generators, S_g - S_h for the confusable pairs, scaled ten-class log posterior (c=.5, equal shares), mean of the lowest quarter of the column differences to the reals, S_0. k2: per-column differences for the main pairs.
usage: igfeat.py OUT DIRS(comma) jobs [tables]"""
import sys,numpy as np
from pathlib import Path
from joblib import Parallel,delayed
from scipy.special import logsumexp
R=Path('scratch/donorlink/dens');PAIRS=[(1,4),(8,9),(7,9),(3,7),(7,8),(6,7),(4,7),(5,7),(1,2),(2,4),(3,9),(1,6),(4,6),(1,5)];PC2=[(1,4),(1,0),(4,0),(5,0),(8,9),(7,9),(3,7),(7,8)]
def load(T,r,dirs):
    P={};z0=None
    for d in dirs:
        z=np.load(R/d/f'{T}_{r}.npz')
        if z0 is None:z0=(z['sz'],z['ok'])
        else:assert np.array_equal(z0[0],z['sz']) and np.array_equal(z0[1],z['ok']),(T,r,d)
        for i,g in enumerate(z['gs']):P[int(g)]=z['PC'][:,i].astype('f4')
    return P,*z0
def one(T,r,OUT,dirs):
    f=R/OUT/f'{T}_{r}.npz'
    if f.exists():return 0
    P,sz,ok=load(T,r,dirs);S={g:p.sum(1) for g,p in P.items()};gs=[g for g in range(1,10) if g in P];o={};d=P[0].shape[1];m=max(2,d//4)
    for g in gs:o[f's{g}']=S[g]-S[0]
    for a,b in PAIRS:
        if a in P and b in P:o[f'p{a}{b}']=S[a]-S[b]
    L=.5*np.column_stack([S[g] for g in [0]+gs]);L=L-logsumexp(L,1,keepdims=True)
    for i,g in enumerate([0]+gs):o[f'l{g}']=np.maximum(L[:,i],-25)
    for g in gs:o[f'q{g}']=np.sort(P[g]-P[0],1)[:,:m].mean(1)
    o['s0']=S[0];k2={f'c{a}{b}_{j}':P[a][:,j]-P[b][:,j] for a,b in PC2 if a in P and b in P for j in range(d)};f.parent.mkdir(parents=True,exist_ok=True);np.savez(f,sz=sz,ok=ok,k=np.column_stack(list(o.values())).astype('f4'),names=np.array(list(o)),k2=np.column_stack(list(k2.values())).astype('f4'),names2=np.array(list(k2)));return 1
if __name__=='__main__':
    from src.data import TABLES
    OUT,dirs,nj=sys.argv[1:4];TT=sys.argv[4].split(',') if len(sys.argv)>4 else list(TABLES);print(sum(Parallel(n_jobs=int(nj))(delayed(one)(T,r,OUT,dirs.split(',')) for T in TT for r in range(4))),'files')
