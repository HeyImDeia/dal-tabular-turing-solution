"""Like atoms.py, but the suspicious values are found with all test rows (more rows, so weaker leaks show up): values of an input that are frequent in the test (>= 1 %) and (nearly) absent among the cached reals. A value that only synthetic rows have is no leak, so the share of the HOLD-OUT REALS with such values is what counts (0 = no leak).
usage: LKDIR=.. (or XC=1 for the inputs of the tree cache) atomt.py N T,T -> per table: largest share among the hold-out reals (input), share among the test rows for the same input, number of inputs with a share above 2 %"""
import sys,os,numpy as np
from pathlib import Path
from src.data import read_table
from src.split import split
XC='scratch/donorlink/xc/';BASE=bool(os.environ.get('XC'));LK=Path(os.environ.get('LKDIR','.'));N=sys.argv[1]
for T in sys.argv[2].split(','):
    t=read_table(T);s=split(t);y=np.asarray(t.y)[s.query];E=None if BASE else np.load(LK/f'z{N}_{T}.npy');o=0;C=[]
    for r in range(4):
        with np.load(f'{XC}z{N}8a/{T}_{r}.npz',allow_pickle=True) as a:g=a['g'].astype(int);V=a['V'][0] if BASE else None
        v=V if BASE else E[o:o+len(g)];o+=len(g);C.append(v[g==0]);W=v[g==99] if r==0 else W
    C=np.concatenate(C);Q,H=W[y<0],W[y==0];R=[]
    for j in range(C.shape[1]):
        u,k=np.unique(W[:,j],return_counts=True);w=k>=.01*len(W);u,k=u[w],k[w]
        if not len(u):continue
        z=np.array([(C[:,j]==x).mean() for x in u])<.1*k/len(W);b=set(u[z].tolist());f=lambda X:float(np.mean([x in b for x in X[:,j].tolist()])) if b else 0.;R.append((f(H),j,f(Q)))
    m=max(R);print(T,f'hold-out {m[0]:.3f} (L{m[1]}, test {m[2]:.3f}) {sum(r[0]>.02 for r in R)} inputs',flush=True)
