"""Table 27: f07 is a quartile (or a difference of quartiles) of n = f03 + 4 numbers with the unit 2.5 steps. For n = 4 k + 1 it is one of the numbers itself, so its code ends in 0, 2, 3, 5, 7 or 8 (all reference reals obey), for n = 4 k + 3 a half, else a quarter can occur.
Inputs: log ratio of the last digit given n mod 4 against all n (shares of the reference reals, digits 1 4 6 9 / 2 3 7 8 / 0 5 taken together), rule broken (1) / obeyed (-1) / no statement (0).
usage: t27in.py check N ; t27in.py OUTDIR N,N"""
import sys;import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from src.data import read_table
from src.split import split
from scratch.links.unit3 import codes
T='T27'
class M:
    def __init__(s):
        t=read_table(T);R=t.x[np.asarray(t.y)==0];s.z={c:codes(T,c,R[c].to_numpy(float)).min() for c in('f03','f07')};q,c=s.raw(t.x.iloc[np.sort(np.asarray(split(t).ref))]);C=np.zeros((4,3));np.add.at(C,(q,c),1);p=(C.sum(0)+1)/(C.sum()+3);s.L=np.log((C+2*p)/(C.sum(1,keepdims=True)+2)/p);print('reference rows',C.astype(int).tolist(),'log ratios',s.L.round(2).tolist())
    def raw(s,X):n=(codes(T,'f03',X.f03.to_numpy(float))-s.z['f03']+4).astype(int);r=((codes(T,'f07',X.f07.to_numpy(float))-s.z['f07'])%5).astype(int);return n%4,np.array([0,1,2,2,1])[r]
    def feats(s,X):q,c=s.raw(X);return np.column_stack([s.L[q,c],np.where(q==1,np.where(c==1,1.,-1.),0.)]).astype('f4')
NAMES=['quartile','rule']
if __name__=='__main__':
    m=M();from scratch.donorlink import rawrows
    if sys.argv[1]=='check':
        from sklearn.metrics import roc_auc_score as auc
        N=int(sys.argv[2]);t=read_table(T);f0=m.feats(t.x.iloc[np.sort(np.asarray(split(t).cal))]);X=pd.concat(rawrows.rows(T,N));g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'].astype(int) for r in range(4)]);f=m.feats(X);print('hold-out reals that break the rule',(f0[:,1]==1).sum(),'of',len(f0),'| simulated, by g',[round((f[g==q,1]==1).mean(),3) for q in range(10)])
        for j,nm in enumerate(NAMES):print('%-10s'%nm,'hold-out mean %5.2f'%f0[:,j].mean(),'| by g',' '.join('%5.2f'%f[g==q,j].mean() if (g==q).any() else '  .  ' for q in range(10)),'| AUC:',' '.join('%.3f'%auc(np.r_[np.ones(len(f0)),np.zeros((g==q).sum())],np.r_[f0[:,j],f[g==q,j]]) if (g==q).any() else '  .  ' for q in range(1,10)))
    else:
        O=Path(sys.argv[1]);O.mkdir(exist_ok=True)
        for N in sys.argv[2].split(','):
            if not (O/f'z{N}_{T}.npy').exists():np.save(O/f'z{N}_{T}.npy',np.concatenate([m.feats(x) for x in rawrows.rows(T,int(N))]).astype('f2'))
        print(T,'inputs',sys.argv[2])
