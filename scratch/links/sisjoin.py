"""Joins the inputs of the sister context (sisq.sh, lkqx) behind the link inputs of the linked tables: A -> OUTA (detector), B -> OUTB (attribution). usage (folder of the build): sisjoin.py T,T N,N [lkx lkx5] [lkz lkz5]"""
import sys,numpy as np
from pathlib import Path
S=Path('scratch/links');I=sys.argv[3:5] or ['lkx','lkx5'];O=sys.argv[5:7] or ['lkz','lkz5']
for T in sys.argv[1].split(','):
    for N in sys.argv[2].split(','):
        nm=f'z{N}_{T}.npy';q=np.load(S/'lkqx'/nm);w=0
        for i,o in zip(I,O):
            f=S/o/nm;f.parent.mkdir(exist_ok=True)
            if f.exists():continue
            a=np.load(S/i/nm);assert len(a)==len(q);x=np.hstack([a,q]).astype('f2');assert np.isfinite(x).all();np.save(f,x);w=x.shape[1]
        print(T,N,len(q),f'rows, {w} inputs' if w else 'rows, there already',flush=True)
