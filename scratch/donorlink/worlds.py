"""Disjoint worlds. For half split rep and context fold c every simulated row is made by a generator trained on half B + the fold of confidently real test rows that is NOT in the context, while all lookups and models use half A + the other fold
(augctx.prep). So no record is ever shared between a simulated row's training sample and its context, as in the competition. Training samples have the size of the generators' hidden sample.
The world of (rep^1, 1-c) is trained exactly on the context rows of (rep, c): its rows serve as context of the per-generator densities. Simulated rows live in sim/<POOLSET>/g<g>/<T>.parquet with __k (copy), __r, __c, __p (1 = scored row, 0 = context only)."""
import os,numpy as np,pandas as pd
from pathlib import Path
SIM=Path('scratch/donorlink/sim');SEL=os.environ.get('AUG','aug1')
ORDER='T02 T25 T27 T10 T30 T21 T15 T08 T31 T36 T23 T35 T07 T37 T33 T28 T04 T06 T13 T16 T17 T26 T11 T14 T03 T01 T05 T12 T18 T19 T22 T29 T32 T34 T38 T09 T24 T20'.split()
def base(n,rep):
    from src.data import read_table
    from src.split import split
    from scratch.donorlink.half2 import halves_of
    t=read_table(n);s=split(t);sr=np.sort(s.ref);ia,ib=halves_of(n,rep,len(sr));a=np.load(f'scratch/donorlink/{SEL}.npz');return t,sr[ia],sr[ib],np.asarray(s.query)[a[n+'_e']],a[n+'_f']
def quart():
    """quarter design (batches z200 and later): context = 3/4 of the visible reference reals + one fold of confident test reals; training samples come from the remaining quarter, the other fold and one half of the calibration reals (split by fold), so that they reach the size of the hidden sample. Contexts of the per-generator densities then come from the three other worlds of the opposite fold."""
    return int(os.environ.get('REPOFF','0'))>=804
def calhalf(n,c):
    from src.data import read_table
    from src.split import split
    t=read_table(n);return np.sort(np.random.default_rng([59,t.index,int(os.environ['REPOFF'])]).permutation(np.sort(split(t).cal))[c::2])
def train_pos(n,rep,c):
    """rows of the table (positions) a generator of world (rep, c) may learn from"""
    t,A,B,E,Ef=base(n,rep);return np.sort(np.concatenate([B,E[Ef==1-c]]+([calhalf(n,c)] if quart() else [])))
def ctx_pos(n,rep,c):
    t,A,B,E,Ef=base(n,rep);return np.sort(np.r_[A,E[Ef==c]])
def allpos(n):
    """visible reference reals and all confident test reals"""
    t,A,B,E,Ef=base(n,0);return np.sort(np.concatenate([A,B,E]+([calhalf(n,0),calhalf(n,1)] if quart() else [])))
def limits(n):
    from src.data import read_table
    t=read_table(n);num=list(t.num);p=np.r_[np.flatnonzero(np.asarray(t.y)==0),allpos(n)];v=t.x.iloc[p][num];return v.min().to_numpy(float),v.max().to_numpy(float)
def size(n,f=1.):
    from src.data import read_table
    from scratch.donorlink.smv import hs
    m=min(len(train_pos(n,r,c)) for r in range(4) for c in(0,1));return hs(read_table(n),f,cap=9.) if quart() else min(int(.97*m),hs(read_table(n),f,cap=9.))
def sample(n,rep,c,m,seed):
    p=train_pos(n,rep,c);r=np.random.default_rng(seed);k=int(.97*len(p))
    if quart() and m>k:
        # too few distinct reals for the hidden sample's size: some rows enter twice, so that everything that depends on the number of rows (training steps, leaf counts) stays right
        i=r.choice(p,k,replace=False);return np.sort(np.r_[i,r.choice(i,m-k,replace=False)])
    return np.sort(r.choice(p,m,replace=False))
def is_z():return os.environ.get('POOLSET','')[:1]=='z'
_C={}
def _load(n,g):
    k=(os.environ['POOLSET'],n,g)
    if k not in _C:
        if len(_C)>12:_C.clear()
        _C[k]=pd.read_parquet(SIM/k[0]/f'g{g}'/f'{n}.parquet')
    return _C[k]
def zrows(n,g,rep):x=_load(n,g);return x[(x['__p']==1)&(x['__r']==rep)].reset_index(drop=True)
def zctx(n,g,rep,c):x=_load(n,g);r=x['__r'].to_numpy();return x[((r!=rep) if quart() else (r==rep^1))&(x['__c']==1-c)].reset_index(drop=True)
def zfold(n,g,rep):return zrows(n,g,rep)['__c'].to_numpy()
if __name__=='__main__':
    # self-check: worlds are disjoint from their contexts; the worlds that provide density contexts were trained on context rows only (quarter design: plus the other half of the calibration reals)
    from src.data import TABLES,read_table
    from scratch.donorlink.smv import hs
    for n in TABLES:
        for r in range(4):
            for c in(0,1):
                a,b=train_pos(n,r,c),ctx_pos(n,r,c);assert len(np.intersect1d(a,b))==0;y=np.asarray(read_table(n).y);assert (y[a]<=0).all()
                for q in ([v for v in range(4) if v!=r] if quart() else [r^1]):
                    m=train_pos(n,q,1-c);assert len(np.intersect1d(a,m))==0
                    if quart():assert np.isin(m,np.r_[b,calhalf(n,1-c)]).all()
                    else:assert np.array_equal(b,m)
        print(n,'sample',size(n),'|H|',hs(read_table(n)),'world',len(a),'context',len(b))
