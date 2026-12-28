"""Simulator pools used by the final matched classifier. Every frame was fitted on the reference reals only. frame(n,g) returns all rows of a generator with a fit id __k; halves(n,g) splits by fit."""
import numpy as np,pandas as pd
from pathlib import Path
from src.generate import encode
SIM=Path('scratch/donorlink/sim')
NP={1:['g1v2'],2:['m_g2','m_g2x'],3:['fA_tvae','fB_tvae'],4:['g4v2'],5:['g5v3'],6:['g6f','g6g','g6h','g6i','g6j'],7:['h1_arf'],8:['fA_ctgan','fB_ctgan'],9:['g9_h50','g9_s06','g9_s09','g9_s12']}
# second batch of simulated rows (other seeds); POOLSET=2 selects it alone, POOLSET=12 both batches (first batch first)
NP2={1:[],2:[],3:['dA_tvae'],4:[],5:[],6:['d6f','d6g','d6h','d6i','d6j'],7:['h2_arf'],8:['dA_ctgan'],9:['d9a']}
import os
if os.environ.get('POOLSET')=='2':NP=NP2
# batch 2 for new half splits: other fits of every trained generator; TVAE/CTGAN copies thinned to 76 rows each
if os.environ.get('POOLSET')=='w':NP={1:[],2:[],3:['dA_tvae','eA_tvae'],4:[],5:[],6:['g6v3'],7:['h2_arf'],8:['dA_ctgan','eA_ctgan'],9:['g9m1','d9a']}
THIN={k:76 for k in('dA_tvae','eA_tvae','dA_ctgan','eA_ctgan')} if os.environ.get('POOLSET')=='w' else {}
if os.environ.get('POOLSET')=='12':NP={g:NP[g]+NP2[g] for g in NP}
# G6V selects another folder of G6 rows (corrected settings and hidden limits, fix6.py)
if os.environ.get('G6V'):NP[6]=[os.environ['G6V']]
def regrid(x,ref,num):
    """restore numeric precision as the generators' post-processing does: round to the column step only when every reference value lies on it, otherwise keep the continuous value (6 decimals)"""
    _,codec=encode(ref,num);x=x.copy()
    for c in num:
        v=x[c].to_numpy(float)
        if c in codec:st,og=codec[c];v=og+np.rint((v-og)/st)*st
        x[c]=np.round(v,6)
    return x
def path(tag,n):return Path('scratch/g6hunt/out')/tag/f'{n}.parquet' if tag.startswith('m_g') else SIM/tag/f'{n}.parquet'
def frame(n,g,cols,ref,num,tags=None,rep=None):
    if tags is None and os.environ.get('POOLSET','')[:1]=='z':  # disjoint worlds (worlds.py): scored rows of one half split
        from scratch.donorlink.worlds import zrows
        x=zrows(n,g,rep);y=x[cols].copy()
        if g==6:y=regrid(y,ref,num)
        return y.assign(__k=x['__k'].to_numpy())
    o=[]
    for i,k in enumerate(tags or NP[g]):
        p=path(k,n)
        if not p.exists():continue
        x=pd.read_parquet(p)
        if k in THIN:x=x[x.groupby('__k').cumcount()<THIN[k]].reset_index(drop=True)
        f=x['__k'].to_numpy() if '__k' in x else np.zeros(len(x),int) if THIN else np.arange(len(x))//150
        x=x[cols]
        if g==6:x=regrid(x,ref,num)
        if g==9:
            # the TabularARGN engine writes its own rare-value token; map it to the table's rare level (or its least frequent one)
            x=x.copy()
            for c in cols:
                if c not in num:
                    w=x[c].astype(str)=='_RARE_'
                    if w.any():v=ref[c].astype(str).value_counts();x[c]=x[c].astype(str).where(~w,'L_RARE' if 'L_RARE' in v.index else v.index[-1])
        o.append(x.assign(__k=100*i+f))
    if not o:raise FileNotFoundError(f'{n} G{g}')
    return pd.concat(o,ignore_index=True)
def draw(n,g,cols,m,r,ref,num,tags=None):
    x=frame(n,g,cols,ref,num,tags)[cols];return x.iloc[r.permutation(len(x))[:m]]
def halves(n,g,cols,ref,num):
    """(context, held-out) rows from different fits: about a quarter of the fits is held out"""
    x=frame(n,g,cols,ref,num);u=np.sort(x['__k'].unique());ho=u[::4] if len(u)>3 else u[:1];h=x['__k'].isin(ho);return x[~h][cols],x[h][cols]
