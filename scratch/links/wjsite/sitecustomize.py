"""Loaded by Python itself when this folder is in PYTHONPATH. Batches z500 and later are TWINS of the normal batch N-300: same surroundings (halves of the visible reals, extra real rows, contexts of the per-generator densities), only the scored simulated rows are others: their hidden samples are made-up real rows (twsim.py). Batches z800 and later are twins of N-600 (rb.sh: made-up real rows themselves as scored rows). Nothing changes for other batch numbers."""
import os,sys,importlib.abc,importlib.util
_M={'scratch.donorlink.half2':('halves_of',),'scratch.donorlink.worlds':('calhalf','zctx')}
def _old():
    r=os.environ.get('REPOFF','0');r=int(r) if r.isdigit() else 0;return None if r<2004 else r-1200 if r<3204 else r-2400
def _wrap(f):
    def g(*a,**k):
        r=_old()
        if r is None:return f(*a,**k)
        s={q:os.environ.get(q) for q in('REPOFF','POOLSET')};os.environ['REPOFF']=str(r);os.environ['POOLSET']=f'z{(r-4)//4}'
        try:return f(*a,**k)
        finally:
            for q,v in s.items():
                if v is None:os.environ.pop(q,None)
                else:os.environ[q]=v
    g.__name__=f.__name__;return g
class _Find(importlib.abc.MetaPathFinder):
    busy=False
    def find_spec(self,name,path=None,target=None):
        if name not in _M or self.busy:return None
        self.busy=True
        try:s=importlib.util.find_spec(name)
        finally:self.busy=False
        if s is None:return None
        e=s.loader.exec_module
        def run(m):
            e(m)
            for q in _M[name]:setattr(m,q,_wrap(getattr(m,q)))
        s.loader.exec_module=run;return s
sys.meta_path.insert(0,_Find())
