"""Extra inputs of a twin batch of a LINKED table (T36 T23 T06) in the form the trainers read: takes the natural link inputs of splt.py (LKTW, default links, /t<N>_<T>.npy, 82 columns: 29 lk, 12 lk5 = missing, 32 lk7, 9 rul) and writes scratch/links/<DIR>/z<N>_<T>.npy with the columns of the normal batch N1 = N-300 in the same folder.
 simulated rows: the 82 columns, everything else (sister context, text columns as classes) missing (NaN); test rows (class 99): all inputs of the normal batch N1, because surroundings and test rows are the same; class 0: missing (attribution models do not use them).
usage (folder of the build): lk36.py N1 T DIR [DIR ..]   e.g. lk36.py 233 T36 lkw5"""
import sys,os,numpy as np
from pathlib import Path
N1,T=int(sys.argv[1]),sys.argv[2];N=N1+300;L=np.load(Path(os.environ.get('LKTW','links'))/f't{N}_{T}.npy').astype('f2');cl=lambda b:[np.load(f'scratch/donorlink/xc/z{b}8a/{T}_{r}.npz',allow_pickle=True)['g'].astype(int) for r in range(4)];A,B=cl(N),cl(N1);assert [int((v==99).sum()) for v in A]==[int((v==99).sum()) for v in B];ga,gb=np.concatenate(A),np.concatenate(B);assert len(ga)==len(L),(len(ga),len(L));assert not (ga==10).any(),'scored real rows (class 10) in the batch: attribution only, build with REAL=0'
q=(ga>0)&(ga<10);fi=np.isfinite(L[:,np.r_[0:29,41:82]]).mean(1);ab=[c for c in range(1,10) if (ga==c).any() and np.isnan(L[ga==c,0]).all()];assert (fi[q&~np.isin(ga,ab)]==1).all() and len(ab)<=3,ab
if ab:print(T,N,'generators without natural link inputs (not in the table, rows of the normal batch):',ab)
for d in sys.argv[3:]:
    P=Path('scratch/links')/d;Y=np.load(P/f'z{N1}_{T}.npy');assert len(Y)==len(gb) and Y.shape[1]>=82;X=np.full((len(ga),Y.shape[1]),np.nan,'f2');X[q,:82]=L[q];X[ga==99]=Y[gb==99];f=P/f'z{N}_{T}.npy';assert not f.exists(),f;np.save(f,X);j=np.r_[0:29,41:82];s=[]
    for c in range(1,10):
        a,b=X[ga==c][:,j].astype(float),Y[gb==c][:,j].astype(float)
        if len(a) and len(b) and c not in ab:s.append(f'G{c} {np.sqrt((((a.mean(0)-b.mean(0))/np.maximum(b.std(0),.05))**2).mean()):.2f}')
    print(T,N,'->',f,X.shape,'missing in simulated rows',int(np.isnan(X[q]).all(0).sum()),'columns; root mean square shift of the others against the normal batch in sd:',' '.join(s),flush=True)
print('LK36DONE')
