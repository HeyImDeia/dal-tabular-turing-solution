"""Join the evidence of the first and second batch of simulated rows (same evidence functions, checked on the query rows and half-B reals, which both runs scored). Row order inside every class: first batch, then second batch, as in half23 and POOLSET=12.
usage: merge_b2.py tables|all pairs... ; a pair is FIRST,SECOND,MERGED,kind with kind d (dens arrays; the second is cut to the first's columns) or c (icd arrays with sz)"""
import sys,numpy as np
from pathlib import Path
from src.data import TABLES
R=Path('scratch/donorlink/dens');tb=TABLES if sys.argv[1]=='all' else sys.argv[1].split(',');G=('g3','g6','g7','g8','g9');bad=[]
for spec in sys.argv[2:]:
    a,b,m,kind=spec.split(',');(R/m).mkdir(exist_ok=True);D=[];n=0
    for T in tb:
        for r in range(4):
            f=R/m/f'{T}_{r}.npz';p,q=R/a/f'{T}_{r}.npz',R/b/f'{T}_{r}.npz'
            if not q.exists() or f.exists():continue
            x,y=dict(np.load(p)),dict(np.load(q));n+=1
            if kind=='d':
                k=x['q'].shape[1];y={u:v[:,:k] for u,v in y.items()};fin=lambda v:np.nan_to_num(v,neginf=-1e3,posinf=1e3);d=max(np.abs(fin(x[u])-fin(y[u])).max() for u in('q','B'));o={u:x[u] for u in('q','B')};o.update({u:np.vstack([x[u],y[u]]) for u in('h',)+G})
            else:
                s,t=x['sz'],y['sz'];assert s[2]==t[2];d=max(np.abs(x[u][:s[2]]-y[u][:s[2]]).max() for u in('r','w') if u in x);o={};ix=lambda i:(slice(s[i],s[i+1]),slice(t[i],t[i+1]))
                for u in x:
                    if u=='sz':continue
                    o[u]=np.concatenate([x[u][:s[2]]]+[z for i in range(2,8) for z in(x[u][ix(i)[0]],y[u][ix(i)[1]])])
                o['sz']=np.r_[0,np.cumsum([s[1],s[2]-s[1]]+[(s[i+1]-s[i])+(t[i+1]-t[i]) for i in range(2,8)])]
            D.append((d,T,r));np.savez_compressed(f,**o)
    D.sort(reverse=True);print(spec,'merged',n,'largest difference on shared rows',[(round(float(d),4),T,r) for d,T,r in D[:4]],'median',round(float(np.median([d for d,*_ in D])),6) if D else None,flush=True)
