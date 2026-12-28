"""Compares two submission files: same rows, largest difference, rank correlation of every column per table (worst one). usage: samefile.py A.csv B.csv"""
import sys,numpy as np,pandas as pd,hashlib
from scipy.stats import rankdata
a,b=(pd.read_csv(p) for p in sys.argv[1:3]);print('sha256',*(hashlib.sha256(open(p,'rb').read()).hexdigest()[:16] for p in sys.argv[1:3]))
k=a.columns[0];assert list(a.columns)==list(b.columns) and (a[k]==b[k]).all(),'other rows or columns'
c=[q for q in a.columns if q!=k];A,B=a[c].to_numpy(float),b[c].to_numpy(float);d=np.abs(A-B);print(len(a),'rows, columns',c);print('largest difference',d.max(),'rows with a difference above 1e-6:',int((d>1e-6).any(1).sum()))
t=a[k].astype(str).str.extract(r'(T\d\d)')[0] if a[k].astype(str).str.contains(r'T\d\d').all() else pd.Series('all',a.index);w=(2.,'','')
for T,i in t.groupby(t).indices.items():
    for j,q in enumerate(c):
        if A[i,j].std()>0 and B[i,j].std()>0:r=np.corrcoef(rankdata(A[i,j]),rankdata(B[i,j]))[0,1];w=min(w,(r,T,q))
print('lowest rank correlation (table, column):',w)
