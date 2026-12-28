"""Limits of the number columns in the hidden sample generator 6 (TabDDPM) was trained on -> scratch/g6_bounds.npz (arrays <table>_lo and <table>_hi, NaN = unknown).
Generator 6 cuts its values at the smallest and largest value of its training sample, so its rows often sit exactly on a limit in several columns at once.
1 candidates: per column and side the values in the outer 2 % of the visible real rows that occur three times and more among the other rows (test rows and labelled synthetic rows), the three with the largest surplus
2 saturated rows: at least 40 % of the number columns (three and more) on a candidate
3 limits: the most frequent values of these rows below and above the median of the real rows
Only the competition's own rows are used, labels only to tell visible real rows from the others. No random numbers.
usage: bounds6.py [OUT.npz] (default scratch/g6_bounds.npz, never overwritten); bounds6.py - compares with the stored file"""
import sys,numpy as np
from pathlib import Path
from src.data import read_table,TABLES
def limits():
    B={}
    for n in TABLES:
        t=read_table(n);y=t.y
        if len(t.num)<2:continue
        X=t.x[t.num].to_numpy(float);R=X[y==0];Q=X[y!=0];d=X.shape[1];cand=[[],[]]
        for j in range(d):
            s=np.sort(R[:,j]);u,c=np.unique(Q[:,j],return_counts=True)
            for side in(0,1):
                r=np.searchsorted(s,u,'left' if side==0 else 'right')/len(s);ok=(c>=3)&((r<=.02) if side==0 else(r>=.98))
                ex=c[ok]-np.array([(s==v).sum() for v in u[ok]])*len(Q)/len(s) if ok.any() else np.array([]);cand[side].append(u[ok][np.argsort(-ex)[:3]] if len(ex) else np.array([]))
        M=np.zeros((len(Q),d),bool)
        for j in range(d):M[:,j]=np.isin(Q[:,j],np.r_[cand[0][j],cand[1][j]])
        sat=M.sum(1)>=(max(3,int(np.ceil(d*.4))) if d>=4 else d)
        if sat.sum()<3:continue
        lo=np.full(d,np.nan);hi=np.full(d,np.nan)
        for j in range(d):
            u,c=np.unique(Q[sat,j],return_counts=True);med=np.median(R[:,j])
            for v,cc in sorted(zip(u,c),key=lambda a:-a[1])[:2]:
                if cc>=2:
                    if v<=med and np.isnan(lo[j]):lo[j]=v
                    elif v>med and np.isnan(hi[j]):hi[j]=v
        B[n+'_lo']=lo;B[n+'_hi']=hi
    return B
if __name__=='__main__':
    a=sys.argv[1] if len(sys.argv)>1 else 'scratch/g6_bounds.npz';B=limits()
    if a=='-':
        Z=np.load('scratch/g6_bounds.npz');assert sorted(Z.files)==sorted(B),'other tables';bad=[k for k in B if not np.array_equal(Z[k],B[k],equal_nan=True)];print(len(B)//2,'tables',sum(np.isfinite(v).sum() for v in B.values()),'limits; different:',bad or 'none');sys.exit(bool(bad))
    assert not Path(a).exists(),a+' exists';np.savez(a,**B);print('saved',a,len(B)//2,'tables')
