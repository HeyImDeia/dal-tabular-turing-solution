"""TabularARGN (G9 family) log density of rows, engine defaults, fitted on half A of the reference reals. Run in .venv-llm (CPU, one thread per worker).
Columns: 0 density per code unit (token probability / bin width), 1 token log probability, 2 histogram marginal density per code unit, 3 number of cells outside the fitted range.
usage: argn_dens.py OUT reps all|lab|T07,T23 [seed] ; env W workers -> dens/OUT/<T>_<rep>.npz, same row lists as dens.py"""
import sys,time,os,warnings;warnings.filterwarnings('ignore');sys.path.insert(0,'.')
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd
OUTD=Path('scratch/donorlink/dens')
def one(a):
    n,rep,OUT,seed=a;f=OUTD/OUT/f'{n}_{rep}.npz'
    if f.exists():return n,rep,0.
    t0=time.time();import torch;torch.set_num_threads(1)
    from mostlyai.engine import TabularARGN,analysis as _a
    from mostlyai.engine._tabular import encoding as _e
    _a.cpu_count=_e.cpu_count=lambda *k:1  # no nested worker pools
    from mostlyai.engine._workspace import Workspace
    from src.data import read_table
    from src.split import split
    from src.generate import encode
    from scratch.donorlink.pools import frame
    from scratch.donorlink.half2 import halves_of,OUT as HALF
    t=read_table(n);s=split(t);cols=list(t.x.columns);num=list(t.num);ref=t.x.iloc[np.sort(s.ref)][cols].reset_index(drop=True);ia,ib=halves_of(n,rep,len(ref));h=pd.read_parquet(HALF/f'{n}_{rep}.parquet');A=ref.iloc[ia].reset_index(drop=True)
    P=[t.x.iloc[s.query][cols],ref.iloc[ib],h[cols]]+[frame(n,g,cols,ref,num,rep=rep)[cols] for g in(3,6,7,8,9)];sz=np.cumsum([0]+[len(x) for x in P]);D=pd.concat(P,ignore_index=True);z,codec=encode(A,num);Z=D.copy()
    for c in num:
        v=D[c].to_numpy(float)
        if c in codec:st,og=codec[c];v=np.rint((v-og)/st)
        Z[c]=v
    for c in t.cat:z[c]=z[c].astype(str);Z[c]=Z[c].astype(str)
    sd=1000*seed+10*t.index+rep;torch.manual_seed(sd);np.random.seed(sd);from scratch.donorlink.argnz import binned;M=TabularARGN(verbose=0,**(dict(tgt_encoding_types=binned(z,num)) if os.environ.get('G9BIN') else {}));M.fit(z);S=Workspace(M.workspace_dir).tgt_stats.read()['columns']
    if os.environ.get('ONLYG'):  # score only the pool rows of these generators (the other rows stay 0)
        u=np.concatenate([np.arange(sz[3+(3,6,7,8,9).index(int(g))],sz[4+(3,6,7,8,9).index(int(g))]) for g in os.environ['ONLYG'].split(',')]);lp=np.zeros(len(Z));lp[u]=np.concatenate([M.log_prob(Z.iloc[u[i:i+3000]].reset_index(drop=True)) for i in range(0,len(u),3000)])
    else:lp=np.concatenate([M.log_prob(Z.iloc[i:i+3000].reset_index(drop=True)) for i in range(0,len(Z),3000)]).astype(float)
    W=np.zeros(len(Z));out=np.zeros(len(Z));mg=np.zeros(len(Z));en={}
    for c in cols:
        if c in num:
            q=S[c];ty=q['encoding_type'].split('_')[-1];en[ty]=en.get(ty,0)+1;v=Z[c].to_numpy(float);x=z[c].to_numpy(float);it=c in codec
            if ty=='BINNED':
                e=np.array(q['bins'],float)
                if len(e)>1:w=np.maximum(np.diff(e),1 if it else 1e-9);i=np.clip(np.searchsorted(e,v,'right')-1,0,len(w)-1);tiny=1. if it else .1*np.median(w);W+=np.log(np.where((v==e[0])|(v==e[-1]),tiny,w[i]));out+=(v<e[0])|(v>e[-1])
            elif ty=='DIGIT' and q['min'] is not None and q['max'] is not None:out+=(v<q['min'])|(v>q['max'])
            u=np.unique(np.quantile(x,np.linspace(0,1,41),method='closest_observation'));u=np.r_[u,u[-1]+(1 if it else 1e-6*max(1,abs(u[-1])))];w=np.maximum(np.diff(u),1 if it else 1e-9);k=np.bincount(np.clip(np.searchsorted(u,x,'right')-1,0,len(w)-1),minlength=len(w))+.5;i=np.clip(np.searchsorted(u,v,'right')-1,0,len(w)-1);mg+=np.log(k[i]/k.sum()/w[i])
        else:p=z[c].value_counts();K=max(Z[c].nunique(),len(p));mg+=np.log((Z[c].map(p).fillna(0).to_numpy(float)+.5)/(len(z)+.5*K))
    E=np.column_stack([lp-W,lp,mg,out]).astype('f');f.parent.mkdir(parents=True,exist_ok=True);M.close();np.savez_compressed(f,**{k:E[sz[i]:sz[i+1]] for i,k in enumerate(['q','B','h','g3','g6','g7','g8','g9'])});return n,rep,time.time()-t0
if __name__=='__main__':
    from src.data import TABLES,read_table
    OUT,reps,tb=sys.argv[1:4];seed=int(sys.argv[4]) if len(sys.argv)>4 else 0;TT=TABLES if tb=='all' else [n for n in TABLES if (read_table(n).y>0).any()] if tb=='lab' else tb.split(',');J=[(n,r,OUT,seed) for r in range(int(reps)) for n in sorted(TT,key=lambda n:-read_table(n).x.size)]
    with ProcessPoolExecutor(int(os.environ.get('W','9'))) as ex:
        for n,r,s in ex.map(one,J,chunksize=1):print(n,r,f'{s:.0f}s',flush=True)
