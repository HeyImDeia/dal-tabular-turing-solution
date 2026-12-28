"""Select in cache OLD the same columns that cache REF kept (base columns by position, evidence columns by name). A missing evidence column (constant in OLD) is filled with zeros. usage: colsame.py REF OLD NEW [n_jobs] [tables]"""
import sys,numpy as np
from pathlib import Path
from joblib import Parallel,delayed
ROOT=Path('scratch/donorlink/xc')
def run(T,ref,old,new):
    miss=set()
    for r in range(4):
        p=ROOT/new/f'{T}_{r}.npz'
        if p.exists():continue
        a=np.load(ROOT/ref/f'{T}_{r}.npz',allow_pickle=True);b=np.load(ROOT/old/f'{T}_{r}.npz',allow_pickle=True);V=b['V'];nb=V.shape[2]-int(b['nx']);sel=a['sel'];nx=int(a['nx']);base=sel[:len(sel)-nx];assert (base<nb).all();nm={str(v):nb+i for i,v in enumerate(b['names'])};o=[V[:,:,base]]
        for q in a['names']:
            if str(q) in nm:o.append(V[:,:,[nm[str(q)]]])
            else:o.append(np.zeros(V.shape[:2]+(1,),V.dtype));miss.add(str(q))
        np.savez(p,V=np.concatenate(o,2),g=b['g'],k=b['k'],nx=nx,names=a['names'],sel=sel)
    return T,sorted(miss)
if __name__=='__main__':
    from src.data import TABLES
    ref,old,new=sys.argv[1:4];nj=int(sys.argv[4]) if len(sys.argv)>4 else 6;TB=sys.argv[5].split(',') if len(sys.argv)>5 else list(TABLES);(ROOT/new).mkdir(parents=True,exist_ok=True)
    for T,m in Parallel(n_jobs=nj)(delayed(run)(T,ref,old,new) for T in TB):
        if m:print(T,'missing columns filled with zero:',m)
    print('done')
