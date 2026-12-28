"""Bring a second-batch cache to the column order of a reference cache: base columns by position, evidence columns by name (ddw_* = ddl_*), missing ones as zeros; copy ids shifted by 1000 so that they stay distinct. usage: algn.py REF NEW OUT jobs [tables]"""
import sys,re,os,numpy as np
from pathlib import Path
from joblib import Parallel,delayed
ROOT=Path('scratch/donorlink/xc')
def run(T,ref,new,out):
    o=[]
    for r in range(4):
        p=ROOT/out/f'{T}_{r}.npz'
        if p.exists():continue
        a=np.load(ROOT/ref/f'{T}_{r}.npz',allow_pickle=True);b=np.load(ROOT/new/f'{T}_{r}.npz',allow_pickle=True);na,nb=a['V'].shape[2]-int(a['nx']),b['V'].shape[2]-int(b['nx']);assert na==nb,(T,r,na,nb);V=b['V'];nm={re.sub('^igk(k?)(w|[zq]\\d+)_',r'igk\1_',re.sub('^igks(w|[zq]\\d+)_','igks_',re.sub('^dd(w|[zq]\\d+)_','ddl_',str(v)))):nb+i for i,v in enumerate(b['names'])};L=[V[:,:,:nb]];miss=[]
        for q in a['names']:
            if str(q) in nm:L.append(V[:,:,[nm[str(q)]]])
            else:L.append(np.zeros(V.shape[:2]+(1,),V.dtype));miss.append(str(q))
        extra=[q for q in nm if q not in set(map(str,a['names']))];k=b['k'].copy();k[k>=0]+=int(os.environ.get('KOFF','1000'));np.savez(p,V=np.concatenate(L,2),g=b['g'],k=k,nx=a['nx'],names=a['names']);o.append((r,miss,extra))
    return T,o
if __name__=='__main__':
    from src.data import TABLES
    ref,new,out,nj=sys.argv[1:5];TT=sys.argv[5].split(',') if len(sys.argv)>5 else list(TABLES);(ROOT/out).mkdir(parents=True,exist_ok=True)
    for T,o in Parallel(n_jobs=int(nj))(delayed(run)(T,ref,new,out) for T in TT):
        for r,m,e in o:
            if m or e:print(T,r,'missing',m,'extra',e)
    print('done',len(list((ROOT/out).glob('*.npz'))))
