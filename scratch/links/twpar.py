"""Sources of the simulated rows of twin batches: unknown (-1), because their source rows are made-up. usage (folder of the build): twpar.py 532,535 T36,T23 -> scratch/donorlink/vs/par/z<N>_<T>.npz"""
import sys,numpy as np
from pathlib import Path
for N in sys.argv[1].split(','):
    for T in sys.argv[2].split(','):
        f=Path(f'scratch/donorlink/vs/par/z{N}_{T}.npz')
        if not f.exists():np.savez(f,**{f'p{r}':np.full((len(np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g']),2),-1) for r in range(4)});print(f)
