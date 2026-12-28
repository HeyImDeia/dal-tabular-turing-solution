"""Per-column evidence of all cached rows in natural units, for the network over columns (ctf.py). One file per table: tok (rows x columns x features), glo (rows x shared row features), tab (rows x standardised cache columns), g, k, r, and for the query rows their position.
Column features: L0 | L1-L0 .. L9-L0 (icga/icgs) | r,w of the reference fits full/own/other block | forest r,w,s | normal score, category flag, log levels, column information, log frequency of the value.
usage: ctdat.py CACHE OUT IGDIRS ICPREFIX FORESTDIR jobs [tables]; env HALFDIR G6V POOLSET REPOFF DENS TV AR as for the cache"""
import sys,os,time,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from pathlib import Path
from joblib import Parallel,delayed
R=Path('scratch/donorlink/dens');XC=Path('scratch/donorlink/xc');OD=Path('scratch/donorlink/ct')
def one(T,C,OUT,ig,ic,rf):
    import warnings;warnings.filterwarnings('ignore')
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    from scratch.donorlink.evadda import order
    from scratch.donorlink.igfeat import load
    from scratch.donorlink.matched10 import dens,feat
    from scratch.donorlink.icrows import table
    f=OD/OUT/f'{T}.npz'
    if f.exists():return T
    HD=Path('scratch/donorlink/sim')/os.environ.get('HALFDIR','half6');O={k:[] for k in('tok','glo','tab','g','k','r')}
    for r in range(4):
        a=np.load(XC/C/f'{T}_{r}.npz',allow_pickle=True);hg=pd.read_parquet(HD/f'{T}_{r}.parquet')['__g'].to_numpy();P,sz,ok=load(T,r,ig);od=order(sz,hg);w=od[ok[od]];assert len(w)==len(a['g']),(T,r)
        z=[np.load(R/(ic+s)/f'{T}_{r}.npz') for s in 'fox'];q=np.load(R/rf/f'{T}_{r}.npz');assert all(np.array_equal(x['ok'],ok) for x in z)
        # position and frequency of a value: only against half A + the row's own context fold of confident test reals (never the half the copies were made from)
        p=table(T,r);M,isc,nA=p['M'],p['isc'],p['nA'];d=M.shape[1];X=M[nA:][w];fo=p['fold'][nA:][w];U=np.zeros_like(X,dtype='f4');LF=np.zeros_like(U);lev=np.zeros(d);from scipy.special import ndtri
        for c in(0,1):
            CX=M[np.r_[np.arange(nA),p['E'][p['Ef']==c]]];nR=len(CX);m=fo==c
            for j in range(d):
                s=np.sort(CX[:,j]);lo,hi=np.searchsorted(s,X[m,j],'left'),np.searchsorted(s,X[m,j],'right');LF[m,j]=np.log((hi-lo+.5)/nR);lev[j]=np.log(len(np.unique(s)))
                if not isc[j]:U[m,j]=ndtri(np.clip((lo+hi)/2/nR,.4/nR,1-.4/nR))
        info=np.mean(P[0][sz[1]:sz[2]],0);n=len(w);L=[P[0][w]]+[P[g][w]-P[0][w] for g in range(1,10)];cst=lambda v:np.broadcast_to(np.asarray(v,'f4')[None],(n,d))
        tok=np.stack([np.clip(v,-12,12)/3 for v in L]+[np.clip(x[k][w],-12,12)/3 for x in z for k in('r','w')]+[np.clip(q[k][w],-12,12)/3 for k in('r','w','s')]+[U,cst(isc),cst(lev/3),cst(info),LF/3],2).astype('f2')
        dz=dens(T,r);E=np.vstack([dz['q'],dz['B'],dz['h']]+[dz[f'g{g}'] for g in(3,6,7,8,9)])[w];S=np.column_stack([P[g][w].sum(1) for g in range(10)]);H=.5*S;H=H-np.logaddexp.reduce(H,1,keepdims=True);sl=lambda v:np.sign(v)*np.log1p(np.abs(v));glo=np.column_stack([sl(feat(E)),S[:,:1]/10,sl(S[:,1:]-S[:,:1]),np.maximum(H,-20)/5,sl(q['n'][w]),sl(q['b'][w])]).astype('f4')
        O['tok'].append(tok);O['glo'].append(np.clip(np.nan_to_num(glo),-20,20).astype('f2'));O['tab'].append(np.clip(a['V'][0],-8,8).astype('f2'));O['g'].append(a['g'].astype('i2'));O['k'].append(a['k'].astype('i4'));O['r'].append(np.full(n,r,'i1'))
    f.parent.mkdir(parents=True,exist_ok=True);np.savez(f,**{k:np.concatenate(v) for k,v in O.items()});return T
if __name__=='__main__':
    from src.data import TABLES
    C,OUT,ig,ic,rf,nj=sys.argv[1:7];TT=sys.argv[7].split(',') if len(sys.argv)>7 else list(TABLES);t0=time.time()
    for T in Parallel(n_jobs=int(nj),return_as='generator_unordered')(delayed(one)(T,C,OUT,ig.split(','),ic,rf) for T in TT):print(T,f'{time.time()-t0:.0f}s',flush=True)
