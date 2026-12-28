"""First stage of the final pipeline: empty lists of extra real test rows, so that no test row influences the simulated batches z150 to z199. usage: noaug.py N[,N..] -> scratch/donorlink/augz<N>.npz"""
import sys,os,numpy as np
from src.data import TABLES
for N in sys.argv[1].split(','):
    f=f'scratch/donorlink/augz{N}.npz';assert 150<=int(N)<200 and not os.path.exists(f),f;R={}
    for T in TABLES:R[T+'_e']=np.zeros(0,int);R[T+'_f']=np.zeros(0,int)
    np.savez(f,**R);print(f)
