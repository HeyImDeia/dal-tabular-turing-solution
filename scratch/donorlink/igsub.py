"""Compact subset of the igfeat.py summary for the network: sums against the reals, main pairs, scaled log posterior. usage: igsub.py IGK OUT"""
import sys,numpy as np
from pathlib import Path
R=Path('scratch/donorlink/dens');a,o=sys.argv[1:3];(R/o).mkdir(exist_ok=True);n=0
W=[f's{g}' for g in range(1,10)]+['p14','p89','p79','p37','p78','p67']+[f'l{g}' for g in range(10)]
for f in sorted((R/a).glob('*.npz')):
    if (R/o/f.name).exists():continue
    z=np.load(f);nm=list(z['names']);np.savez(R/o/f.name,sz=z['sz'],ok=z['ok'],k=z['k'][:,[nm.index(w) for w in W]]);n+=1
print(n,'files',len(W),'columns')
