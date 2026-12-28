"""Two-block cut of generator G2 for the current batch (sign per column in the order num + cat; larger block = +). Batches made before 12:40 on Dec 23 (b, w, z1, z102, z11, z112, z12, z122) use the first estimate scratch/challenge/cut1.npz; later ones cutA.npz or cutB.npz (mkcut.py), which differ only where the evidence leaves two solutions."""
import os
import numpy as np
def which():
    N=(int(os.environ.get('REPOFF','0'))-4)//4
    return 'scratch/challenge/cut1.npz' if N<2 or N in(11,12) else 'scratch/donorlink/cutB.npz' if N in(3,5,14,16,18) or (N>=70 and N%2) else 'scratch/donorlink/cutA.npz'
def load(n):return np.load(which())[n]
