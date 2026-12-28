"""Twin batch N = N1+300 with real rows of a linked table as sources (simsis.py), step 2: the same source rows as scored real rows (class 10, SP10=1) in the file of the copying generators; generators in KEEP (absent from the table) taken from the normal batch, NE rows per copy (only scaling and tables need them).
usage: mktw.py N1 T S [KEEP=7,9] ; env REAL=0 leaves the scored real rows out (attribution only), MX, NE -> sim/halfz<N>/<T>_<r>.parquet, sim/z<N>/g<KEEP>/<T>.parquet, vs/rb/z<N>_<T>.npz"""
import sys,os,numpy as np,pandas as pd
from pathlib import Path
N1,T,SI=int(sys.argv[1]),sys.argv[2],sys.argv[3];KP=[int(v) for v in (sys.argv[4] if len(sys.argv)>4 else '7,9').split(',') if v in('7','9')];N=N1+300;S=Path('scratch/donorlink/sim');O=Path('scratch/donorlink/vs/rb');O.mkdir(parents=True,exist_ok=True);NE=int(os.environ.get('NE','75'));os.environ['REPOFF']=str(4+4*N);os.environ['SIMSIS']='\n'.join([T,SI,str(N),'-'])
from scratch.ideas.simsis import pool
t,X,L=pool(T,SI,N1);rg=np.random.default_rng([97,int(T[1:]),N]);use=np.zeros(len(X),int);M=[];n=min(int(os.environ.get('MX','1100')),int(L.sum(0).min()))
for g in KP:f=S/f'z{N}/g{g}/{T}.parquet';f.parent.mkdir(parents=True,exist_ok=True);x=pd.read_parquet(S/f'z{N1}/g{g}/{T}.parquet');x=x[x['__p']==1];x[x.groupby(['__r','__c','__k']).cumcount()<NE].reset_index(drop=True).to_parquet(f)
if os.environ.get('REAL','1')=='0':
    # attribution only: no scored real rows, the copying generators stay as half8.py made them
    np.savez(O/f'z{N}_{T}.npz',r=np.zeros(0,int),c=np.zeros(0,int),id=np.zeros(0,int));print('z%d'%N,T,'<-',SI,'no scored real rows',*(f'| G{g} {len(pd.read_parquet(S/f"z{N}/g{g}/{T}.parquet"))}' for g in(3,6,7,8,9)),flush=True);sys.exit()
for r in range(4):
    f=S/f'halfz{N}/{T}_{r}.parquet';h=pd.read_parquet(f);h=h[h['__g']<10].reset_index(drop=True);P=[h]
    for c in(0,1):e=np.flatnonzero(L[:,r,c]);i=e[np.lexsort((rg.random(len(e)),use[e]))[:n]];i=rg.permutation(i);use[i]+=1;P.append(X.iloc[i].reset_index(drop=True).assign(__g=10,__k=0,__c=c));M.append(np.c_[np.full(n,r),np.full(n,c),i])
    o=pd.concat(P,ignore_index=True)[list(h.columns)]
    for c in h.columns:o[c]=o[c].astype(h[c].dtype)
    o.to_parquet(f)
M=np.concatenate(M);np.savez(O/f'z{N}_{T}.npz',r=M[:,0],c=M[:,1],id=M[:,2]);print('z%d'%N,T,'<-',SI,'real rows',len(M),'per surrounding',n,'different',int((use>0).sum()),'uses per row',np.bincount(use).tolist(),'| copying file, last split',o['__g'].value_counts().to_dict(),*(f'| G{g} {len(pd.read_parquet(S/f"z{N}/g{g}/{T}.parquet"))}' for g in(3,6,7,8,9)),flush=True)
