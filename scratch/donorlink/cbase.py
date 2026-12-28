"""Row bookkeeping of the final pipeline without any older model: y (0 hold-out real, 1..9 labelled, -1 test) and the positions of every table's query rows (split.query order) in the stacked arrays, tables in the order of src.data.TABLES. Same layout as the older Bench object."""
import numpy as np
from src.data import TABLES,read_table
from src.split import split
_y=[np.asarray(read_table(T).y)[split(read_table(T)).query] for T in TABLES]
y=np.concatenate(_y);_o=np.cumsum([0]+[len(v) for v in _y]);index=[np.arange(_o[i],_o[i+1]) for i in range(len(TABLES))];TE=[ix[y[ix]<0] for ix in index]
if __name__=='__main__':
    from scratch.donorlink.ev4 import b
    assert np.array_equal(b.y,y) and all(np.array_equal(np.asarray(a),c) for a,c in zip(b.index,index));print('same layout as the older code:',len(y),'rows',len(index),'tables')
