"""REAL rows of a linked table as SOURCES of the generators: twin batch N = N1+300 (same surroundings as the normal batch N1, scratch/links/wjsite/sitecustomize.py). Runs one of the unchanged simulators (half8.py, ganz.py, ganset.py, gan8m.py, ddpmz2.py, arfz.py, argnz.py); hidden samples = random different rows of the linked table S (coordinates of T, siselig.py) that have no record in the context of the surrounding and none among the query rows of T (SPOOL=all: also those; SPOOL=<file.npz with 'use'>: own choice of rows).
usage (environment of batch N, PYTHONPATH=.:scratch/links/wjsite): simsis.py T S N script.py [its arguments]"""
import os,sys
if 'SIMSIS' not in os.environ:os.environ['SIMSIS']='\n'.join(sys.argv[1:])
_A=os.environ['SIMSIS'].split('\n');_T,_SI,_N,_S=_A[:4];_N=int(_N);assert 500<=_N<800 and os.environ['REPOFF']==str(4+4*_N);sys.path.insert(0,'.')
import warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
import src.data as _D,src.split as _Sp
_rt,_sp=_D.read_table,_Sp.split
def pool(T,SI,N1):
    """rows of the list, usable rows (rows x split x context fold)"""
    t=_rt(T);a=np.load(f'scratch/ideas/t/sis/{T}_{SI}_all.npz');cols=[str(c) for c in a['cols']];num=list(t.num);assert cols==list(t.x.columns);P=pd.DataFrame({c:a['c_'+c] for c in cols});ok=np.ones(len(P),bool);sp=os.environ.get('SPOOL','')
    for c in cols:
        if c in num:P[c]=P[c].astype(float)
        else:P[c]=P[c].astype(str).astype(object);ok&=P[c].isin(set(t.x[c].astype(str))).to_numpy()
    if not sp:ok&=~(a['mhold']|a['mtest']|a['mlab'])
    elif sp!='all':ok&=np.load(sp)['use']
    return t,P,a[f'elig_{N1}']&ok[:,None,None]
_t,_P,_L=pool(_T,_SI,_N-300);_n0=len(_t.y);_tab=_D.Table(_T,np.r_[_t.ids,np.array([f'p{i}' for i in range(len(_P))],object)],np.r_[_t.y,np.full(len(_P),-5,np.int8)],pd.concat([_t.x,_P],ignore_index=True))
def _read(n):return _tab if n==_T else _rt(n)
def _split(t,*a):return _sp(_t if t.name==_T else t,*a)
_D.read_table=_read;_Sp.split=_split
import scratch.donorlink.worlds as _W
def _sample(n,rep,c,m,seed):
    assert n==_T;p=np.flatnonzero(_L[:,rep,c]);assert len(p)>=m,(len(p),m);return np.sort(_n0+np.random.default_rng(seed).choice(p,m,replace=False))
_W.sample=_sample;_W.allpos=lambda n:_n0+np.flatnonzero(_L.any((1,2)))
if __name__=='__main__':
    print(_T,'<-',_SI,'batch',_N,os.path.basename(_S),'usable per surrounding',_L.sum(0).ravel().tolist(),'different',int(_L.any((1,2)).sum()),'hidden sample',_W.size(_T),flush=True);sys.argv=[_S]+_A[4:];exec(compile(open(_S,encoding='utf-8').read(),_S,'exec'),globals())
elif __name__=='__mp_main__':sys.argv=[_S]+_A[4:];exec(compile(open(_S,encoding='utf-8').read(),_S,'exec'),globals())   # Windows starts the worker processes of the script anew: they need its functions too (on Linux they are copies of this process)
