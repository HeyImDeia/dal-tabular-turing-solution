"""Number lattice of every number column (visible reals): largest step that explains all values; also with a share of values allowed off the lattice."""
import numpy as np,pickle
from src.data import TABLES,read_table
from scratch.donorlink.latt import grid
O={}
for T in TABLES:
    t=read_table(T);y=np.asarray(t.y)
    for c in t.num:
        x=t.x[c].to_numpy(float)[y==0];g=grid(x);O[T,c]=(g,len(np.unique(x)),len(x),x.min(),x.max())
pickle.dump(O,open('scratch/links/lattice.pkl','wb'))
for T in TABLES:print(T,' '.join(f"{c}:{'-' if o[0] is None else '%.3g'%o[0][0]}({o[1]})" for (S,c),o in O.items() if S==T))
