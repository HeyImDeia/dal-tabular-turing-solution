"""Compact table of the reference-based evidence (icd.py, pcd2.py) for the network: per-column scores of the most informative columns plus row sums and minima. Columns are chosen by their mean log ratio on the reals of half B, never by synthetic rows. Row order: query | B | h | g3 | g6..g9 (sz gives the borders)."""
import os,numpy as np,pandas as pd
from pathlib import Path
R=Path('scratch/donorlink/dens');SRC=dict(full='if1',own='io1',seq='',oth='ix1',rf='pr1')
if os.environ.get('SRCM'):SRC={k:(v+(os.environ['SRCM'] if os.environ['SRCM']!='1' else 'm') if v else '') for k,v in SRC.items()}  # both batches of simulated rows (merge_b2.py)
K1,K2,K3=(int(v) for v in os.environ.get('ICK','16,8,0').split(','))
def load(T,r,src=SRC):return {k:np.load(R/v/f'{T}_{r}.npz') for k,v in src.items() if v}
def ranks(T,reps,src=SRC):
    """information of every column (mean log ratio on half-B reals) averaged over the half splits, so that all splits use the same columns"""
    o={}
    for k in('full','own','seq'):
        if src.get(k):
            m=[]
            for r in reps:z=np.load(R/src[k]/f'{T}_{r}.npz');sz=z['sz'];m.append(z['r'][sz[1]:sz[2]].mean(0))
            o[k]=np.argsort(-np.mean(m,0),kind='stable')
    return o
def icfeat(T,r,src=SRC,K1=K1,K2=K2,K3=K3,groups='abcdef',rk=None):
    Z=load(T,r,src);sz=Z['full']['sz'];B=slice(sz[1],sz[2]);o={};top=lambda v,k,nm:(np.argsort(-v[B].mean(0)) if rk is None else rk[nm])[:k]
    def sums(nm,v):
        s=np.sort(v,1);d=v.shape[1];o[nm+'_sum']=v.sum(1);o[nm+'_min']=s[:,0]
        if d>1:o[nm+'_low']=s[:,:max(2,d//4)].mean(1)
    f=Z['full'];rf,wf=f['r'],f['w']
    if 'a' in groups:
        for j in top(rf,K1,'full'):
            o[f'r{j}']=rf[:,j]
            if np.abs(wf[:,j]).max()>0:o[f'w{j}']=wf[:,j]
    if 'b' in groups:
        sums('full',rf);o['full_w2']=(wf**2).sum(1);o['full_wmax']=np.abs(wf).max(1)
    if 'c' in groups and 'own' in Z:
        ro,wo=Z['own']['r'],Z['own']['w'];sums('own',ro);o['own_w2']=(wo**2).sum(1)
        for j in top(ro,K2,'own'):
            o[f'or{j}']=ro[:,j]
            if np.abs(wo[:,j]).max()>0:o[f'ow{j}']=wo[:,j]
    if 'd' in groups and 'seq' in Z:
        rs,ws=Z['seq']['r'],Z['seq']['w'];sums('seq',rs);o['seq_w2']=(ws**2).sum(1)
        for j in top(rs,K3,'seq'):
            o[f'sr{j}']=rs[:,j]
            if np.abs(ws[:,j]).max()>0:o[f'sw{j}']=ws[:,j]
    if 'e' in groups and 'oth' in Z:sums('oth',Z['oth']['r']);o['oth_w2']=(Z['oth']['w']**2).sum(1)
    if 'f' in groups and 'rf' in Z:
        p=Z['rf'];sums('rf',p['r']);sums('rfs',p['s']);n,b=p['n'],p['b']
        for k in range(n.shape[1]):o[f'nn{k}']=n[:,k]
        for k in range(b.shape[1]):o[f'bl{k}']=np.clip(b[:,k],-60,60)
    D=pd.DataFrame(o).astype('f4').replace([np.inf,-np.inf],0).fillna(0);return D,sz
