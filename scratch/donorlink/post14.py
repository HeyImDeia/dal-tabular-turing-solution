"""Composition of the test per table and ten-class row posterior, final pipeline (no older model enters). Moment estimates of zc5.py (or zc2.py) under the design facts: at most 7 of 9 generators per table, FL..CAP rows for each present one, prior over the number of present generators learned over the tables. Row posterior: likelihood ratios of the model parts, scaled (row and column scaling) so that the expected counts match the composition.
usage: post14.py PARTS NEWNAME MOMENT_PREFIX[,PREFIX..] -> scratch/donorlink/post10_<NEWNAME>.npz (C expected rows, Q presence, PO posterior); env FL 25, CAP .095, INF 1.5 (inflation of the standard errors), TP 1.15 (sharpening of the averaged log ratios)"""
import sys,os
from pathlib import Path
import numpy as np
from itertools import combinations
from joblib import Parallel,delayed
from scipy.special import logsumexp
from src.data import TABLES
E=lambda k,v:float(os.environ.get(k,v));FL,CAP,KM,INF,TP=E('FL',25),E('CAP',.095),7,E('INF',1.5),E('TP',1.15)
PAT=[p for k in range(3,KM+1) for p in combinations(range(9),k)];KS=np.array([len(p) for p in PAT])
def table(i,PF):
    from scratch.donorlink.cbase import TE
    T=TABLES[i];n=len(TE[i]);Es=[]
    for pf in PF:
        f=Path(f'scratch/donorlink/vs/{pf}_{T}.npz')
        if f.exists():a=np.load(f);Es.append((a['x'],a['Cv']))
    assert Es,T
    # average of the runs: same test rows, so the errors are taken as fully shared
    x=np.mean([e[0] for e in Es],0);V=np.mean([e[1] for e in Es],0)*INF**2;W=np.linalg.inv(V+1e-12*np.eye(9));q=W@x;R=[]
    for p in PAT:
        lo,hi=np.full(9,0.),np.full(9,1e-6);pp=list(p);lo[pp]=min(FL/n,CAP);hi[pp]=max(CAP,FL/n*1.2);z=np.clip(x,lo,hi)
        for _ in range(300):
            z0=z.copy()
            for j in range(9):z[j]=np.clip((q[j]-W[j]@z+W[j,j]*z[j])/W[j,j],lo[j],hi[j])
            if abs(z-z0).max()<1e-7:break
        R.append((float((x-z)@W@(x-z)),z))
    return x*n,np.sqrt(np.diag(V))*n,np.array([r[0] for r in R]),np.array([r[1] for r in R]),n
if __name__=='__main__':
    from scratch.donorlink.cbase import y,index
    PARTS,NEW,PF=sys.argv[1].split(','),sys.argv[2],sys.argv[3].split(',');f=f'scratch/donorlink/post10_{NEW}.npz';assert not os.path.exists(f),f
    R=Parallel(n_jobs=int(os.environ.get('J','4')))(delayed(table)(i,PF) for i in range(38));cn=np.bincount(KS,minlength=10).astype(float);kk=(np.arange(10)<=KM)&(np.arange(10)>=3);pk=np.where(kk,1.,0);pk/=pk.sum()
    for _ in range(300):
        PS=[]
        for r in R:v=-.5*r[2]+np.log(pk[KS]/cn[KS]+1e-300);v=np.exp(v-v.max());PS.append(v/v.sum())
        new=np.array([sum(v[KS==c].sum() for v in PS) for c in range(10)])+.1*kk;new/=new.sum()
        if abs(new-pk).max()<1e-7:break
        pk=new
    M=np.zeros((len(PAT),9),bool)
    for j,p in enumerate(PAT):M[j,list(p)]=True
    C=np.zeros((38,10));Q=np.zeros((38,9));PO=np.zeros((len(y),10))
    for i,(v,r) in enumerate(zip(PS,R)):
        n=r[4];z=v@r[3];Q[i]=v@M;C[i,1:]=z*n;C[i,0]=n-C[i,1:].sum();ix=index[i];L=np.mean([np.log(np.load(Path('scratch/g6hunt/pred')/t/f'{TABLES[i]}.npz')['P'].astype(float)+1e-7).mean(0) for t in PARTS],0);L=TP*(L-L[:,[0]]);te=y[ix]<0;t_=np.maximum(C[i],1e-3)/n;c=np.log(t_)
        for _ in range(500):
            S=L[te]+c;S-=logsumexp(S,1,keepdims=True);m=np.exp(S).mean(0);c+=.7*np.log(t_/np.maximum(m,1e-12))
            if abs(m-t_).max()<1e-7:break
        S=L+c;PO[ix]=np.exp(S-logsumexp(S,1,keepdims=True))
    np.savez(f,C=C,Q=Q,PO=PO);nt=np.array([r[4] for r in R]);print('prior over the number present',pk.round(3),'| synthetic share %.3f, expected present cells %.1f'%(C[:,1:].sum()/nt.sum(),Q.sum()))
    for i in range(38):print(TABLES[i],int(nt[i]),'|',' '.join(f'{C[i,g+1]:4.0f}({Q[i,g]:.1f})' for g in range(9)),f'= {C[i,1:].sum():.0f} {C[i,1:].sum()/nt[i]:.2f}')
