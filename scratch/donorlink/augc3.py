"""Extra real test rows for the second-stage batches by multiple imputation: every test row enters batch N with its probability of being real (first-stage posterior), a new draw and a new random fold split per batch. With a calibrated posterior the drawn rows have the distribution of the real rows; taking the most probable rows instead (augc2.py) leaves out the reals that look synthetic (ebias.py: AUC against visible reals .554 instead of .523 in T06, .537 instead of .512 in T23).
The hold-out reals (known to be real) are always added; like the test rows they are scored with the fold of the context they are not in, so they stay usable as a check.
usage: augc3.py POST N[,N..] -> scratch/donorlink/augz<N>.npz with <T>_e (positions within split.query) and <T>_f (fold 0/1)"""
import sys,os,numpy as np
from src.data import TABLES
from scratch.donorlink import cbase as b
P=np.load(f'scratch/donorlink/post10_{sys.argv[1]}.npz')['PO'];first=True
for N in sys.argv[2].split(','):
    R={};S=np.zeros(2);t_=[]
    for T,ix in zip(TABLES,b.index):
        te=np.flatnonzero(b.y[ix]<0);p=P[ix][te,0];r=np.random.default_rng([31,int(T[1:]),int(N)]);e=np.sort(np.r_[np.flatnonzero(b.y[ix]==0),te[r.random(len(te))<p]]);R[T+'_e']=e;R[T+'_f']=r.permutation(np.arange(len(e))%2);c=(1-P[ix][e,0]).sum();S+=[len(e),c];t_.append(f'{T}:{len(e)}({c:.0f})')
    if first:print(' '.join(t_));first=False
    f=os.environ.get('OUTD','scratch/donorlink')+f'/augz{N}.npz';assert not os.path.exists(f),f+' exists';np.savez(f,**R);print(N,'rows %d, expected synthetic %.0f'%tuple(S))
