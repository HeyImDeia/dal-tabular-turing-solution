"""After the caches of a disjoint-worlds batch are complete for some tables: keep only what training needs. CACHE 8a -> first view only; intermediate caches and derived densities of these tables are deleted (all made by zev.sh/runz.sh). usage: slim.py z2 tables"""
import sys,os,numpy as np
from pathlib import Path
Z=sys.argv[1];TB=sys.argv[2].split(',');X=Path('scratch/donorlink/xc');D=Path('scratch/donorlink/dens');n=0;assert Z[0]=='z' and Z[1:].isdigit()
for T in TB:
    assert (Path('scratch/donorlink/ct')/(os.environ.get('CTP','c8')+Z)/f'{T}.npz').exists() and all((X/f'{Z}{k}'/f'{T}_{r}.npz').exists() for k in('8a','7t') for r in range(4)),T
    for r in range(4):
        p=X/f'{Z}8a'/f'{T}_{r}.npz';a=dict(np.load(p,allow_pickle=True))
        if len(a['V'])>1:a['V']=a['V'][:1];q=p.with_name(p.stem+'.tmp.npz');np.savez(q,**a);os.replace(q,p)
        for k in('5x','5','6','6a','6s','6t','7','7a','8'):
            q=X/f'{Z}{k}'/f'{T}_{r}.npz'
            if q.exists():n+=q.stat().st_size;q.unlink()
        for k in(f'igk{Z}',f'igkk{Z}',f'igks{Z}'):
            q=D/k/f'{T}_{r}.npz'
            if q.exists():n+=q.stat().st_size;q.unlink()
print(len(TB),'tables slimmed, freed %.1f GB'%(n/1e9))
