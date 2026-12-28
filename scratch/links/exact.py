"""Known numbers of real test rows from the table sizes found by latn2.py: a quarter of the N real rows of a table is the hidden sample of the generators, so N - round(N/4) - visible reals of them are test rows. Only clear sizes count (share of the best candidate > .85, log ratio > 5, close to the estimate of FUSION). The linked tables T36, T23, T06 lost real rows after the standardisation, their size says nothing about the test rows.
usage: exact.py NTRUE.npz FUSION(.npz with PO) OUT.npz      (OUT: table name -> number of real test rows, read by post15.py)"""
import sys,numpy as np
from src.data import TABLES,read_table
from scratch.donorlink.cbase import index,y as Y
z=np.load(sys.argv[1]);PO=np.load(sys.argv[2])['PO'];O={}
for T,N,p,l in zip(z['T'].astype(str),z['N'],z['p'],z['l']):
    i=list(TABLES).index(T);ix=index[i];m=Y[ix]<0;e=PO[ix][m][:,0].sum();n=int(m.sum());v=int((np.asarray(read_table(T).y)==0).sum());R=int(N)-int(round(int(N)/4))-v;ok=p>.85 and l>5 and abs(R-e)<15+.25*(n-e) and T not in('T36','T23','T06')
    print(f'{T} N {N} (share {p:.3f}, log ratio {l:.1f}): real test rows {R}, estimate {e:.0f}'+('' if ok else '  NOT USED'))
    if ok:O[T]=R
np.savez(sys.argv[3],**O);print(len(O),'tables ->',sys.argv[3])
