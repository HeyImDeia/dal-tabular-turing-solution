"""Label-free per-table 10-class TabICLv2 with matched simulators as context. Nothing but s.ref and ref-fitted sims enters the context.
usage: matched.py TAG shard/nshards [g6=all|cx]"""
import sys,os,warnings;sys.path.insert(0,'.');sys.path.insert(0,'scratch/challenge/icldeps');os.environ['HF_HUB_OFFLINE']='1';warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,torch,time
from pathlib import Path
from tabicl import TabICLClassifier
from src.data import TABLES,read_table
from src.split import split
from src.generate import snap
from scripts.t2_0952.tabicl_replicas import encode_table,CKPT
O='scratch/g6hunt/out';D='data/generated/ref'
def bank(n,g6):
    P={1:[f'{O}/m_g1'],2:[f'{O}/m_g2'],3:[f'{D}/tvae_snap',f'{D}/tvae_ps'],4:[f'{O}/m_g4'],5:[f'{D}/smote_int_snap',f'{D}/smote_int_ps'],7:[f'{D}/arf_int_snap',f'{D}/arf_int_ps'],8:[f'{O}/m_g8',f'{O}/m_g8',f'{D}/ctgan'],9:[f'{D}/argn_ps',f'{O}/m_g9']}
    P[6]=[f'{O}/all_lr0.002_s4000',f'{O}/all_lr0.002_s8000'] if g6=='all' else ['cx/ddpm_l_s0','cx/ddpm_s_s0'];return P
def load(p,n):
    return pd.read_parquet(f'scratch/cx20/results/gen/{p[3:]}_{n}.parquet' if p.startswith('cx/') else f'{p}/{n}.parquet')
class Fast(TabICLClassifier):
    def _load_model(self):
        if not hasattr(self,'model_'):super()._load_model()
if __name__=='__main__':
    tag,sh=sys.argv[1],sys.argv[2];g6=sys.argv[3] if len(sys.argv)>3 else 'all';i0,k=map(int,sh.split('/'));out=Path('scratch/g6hunt/pred')/tag;out.mkdir(parents=True,exist_ok=True);m=300
    clf=Fast(model_path=CKPT,allow_auto_download=False,device='cuda',n_estimators=4,batch_size=2,random_state=0,n_jobs=1,norm_methods=['none','power'],use_amp=True,kv_cache=False)
    for n in TABLES[i0::k]:
        if (out/f'{n}.npz').exists():continue
        t0=time.time();t=read_table(n);s=split(t);cols=list(t.x.columns);ref=t.x.iloc[np.sort(s.ref)][cols].reset_index(drop=True);q=t.x.iloc[s.query][cols];r=np.random.default_rng(int(n[1:]));B=bank(n,g6);A=[]
        try:
            for rep in range(2):
                L=[ref.sample(min(m,len(ref)),random_state=rep)];y=[np.zeros(len(L[0]),int)]
                for g in range(1,10):
                    e=[]
                    for p in B[g]:
                        x=load(p,n)[cols];x=x.sample(min(len(x),m//len(B[g])),random_state=rep+7*len(e));e.append(snap(x,ref,t.num) if g==6 else x)
                    e=pd.concat(e);L.append(e);y.append(np.full(len(e),g))
                for mode in ('raw','rank'):
                    M=encode_table([ref]+L+[q],t,mode,len(ref));clf.fit(np.vstack(M[1:-1]),np.concatenate(y));A.append(np.vstack([clf.predict_proba(M[-1][a:a+1024]) for a in range(0,len(q),1024)]))
        except FileNotFoundError as ex:print('missing',n,ex,flush=True);continue
        np.savez_compressed(out/f'{n}.npz',P=np.stack(A).astype('f'));print(n,f'{time.time()-t0:.0f}s',flush=True)
