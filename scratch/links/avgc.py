"""Mean of two composition files (post17.py from the simulated moments, mlcomp.py from the row likelihoods of the final models). usage: avgc.py NEW A B -> scratch/donorlink/post10_<NEW>.npz"""
import sys,numpy as np
from pathlib import Path
n,a,b=sys.argv[1:4];f=Path(f'scratch/donorlink/post10_{n}.npz');assert not f.exists(),f;A,B=[np.load(f'scratch/donorlink/post10_{k}.npz') for k in(a,b)];C=(A['C']+B['C'])/2;Q=(A['Q']+B['Q'])/2;assert (abs(A['C'].sum(1)-B['C'].sum(1))<2).all();np.savez(f,C=C,Q=Q);print(f,'expected present cells',Q.sum().round(1),'uncertain',int(((Q>.1)&(Q<.9)).sum()),'rms difference of the counts',np.sqrt(((A['C']-B['C'])[:,1:]**2).mean()).round(1))
