"""One tag for parts that exist under different names in different tables: every table gets the file of the first tag of the list that holds it. usage (folder of the build): pickp.py NEWTAG "NSQ1|NSP1" -> scratch/g6hunt/pred/<NEWTAG>/<T>.npz (copies) and sources.txt"""
import sys,shutil
from pathlib import Path
from src.data import TABLES
P=Path('scratch/g6hunt/pred');o=P/sys.argv[1];o.mkdir(exist_ok=True);L=[]
for T in TABLES:
    a=[q for q in sys.argv[2].split('|') if (P/q/f'{T}.npz').exists()];assert a,f'no part for {T}';shutil.copyfile(P/a[0]/f'{T}.npz',o/f'{T}.npz');L.append(f'{T} {a[0]}')
(o/'sources.txt').write_text('\n'.join(L)+'\n');print(sys.argv[1],{q:sum(v.endswith(' '+q) for v in L) for q in sys.argv[2].split('|')})
