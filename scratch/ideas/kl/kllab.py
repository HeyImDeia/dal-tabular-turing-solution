"""Judge of the KL part on the REAL labelled rows of all tables (the only rows with true labels; simulated rows are too kind to generators whose rows are put together from visible reals, above all G4). new = (1-a) x blend of the other attribution parts + a x KL. Per cell: log p of the true generator and AUC against the test rows; a test row counts with its probability to be another synthetic row, taken from the new blend for both sides. (Every side with its own posterior rewards sharpness: the base with its log odds x 1.4 "gains" +.003. On simulated rows with known classes these weights give 90 % of the true gain, own weights 40 %: scratch/ideas/jbias.py.) Paired differences with errors over the rows. Generators below 30 % presence in post10_<PFU> are skipped, they have no cell in the score.
usage (project folder): kllab.py KLTAG "TXF1*1+NSF1*.5+NSF2*.5" [.2,.3,.5] [DROP="4,7": KL does not change the probability of these generators] ; env FIN=NX18 PFU=NX18c"""
import sys,os;sys.path.insert(0,'.');import numpy as np
from pathlib import Path
from src.data import TABLES,read_table
from src.split import split
from scratch.donorlink.cbase import index
P=Path('scratch/g6hunt/pred');D=Path('scratch/donorlink/kl')/sys.argv[1];SP=[(a.split('*')[0],float((a.split('*')+['1'])[1])) for a in sys.argv[2].replace(' ','').split('+')];WT=[float(a) for a in (sys.argv[3] if len(sys.argv)>3 else '.2,.3,.5').split(',')];DR=[int(c) for c in (sys.argv[4] if len(sys.argv)>4 else '').split(',') if c];PO=np.load(f"scratch/donorlink/final_{os.environ.get('FIN','NX18')}.npz")['PO'];PQ=np.load(f"scratch/donorlink/post10_{os.environ.get('PFU','NX18c')}.npz")['Q'];nz=lambda x:x-np.logaddexp.reduce(x,-1,keepdims=True);ALL={};PG={}
def pick(t,T):
    for q in t.split('|'):
        if (P/q/f'{T}.npz').exists():return P/q/f'{T}.npz'
    raise SystemExit(f'part missing: {t} {T}')
def wauc(a,b,w):o=np.argsort(b,kind='stable');s=b[o];c=np.r_[0,np.cumsum(w[o])];return (c[np.searchsorted(s,a,'left')]+c[np.searchsorted(s,a,'right')])/2/c[-1]
for T in TABLES:
    if not (D/f'{T}.npz').exists():continue
    z=np.load(D/f'{T}.npz');rows=z['rows'];y=np.asarray(read_table(T).y);y=y[np.asarray(split(read_table(T)).query)].astype(int)[rows]
    if not (y>0).any():continue
    K=nz(nz(np.log(z['P'].astype('f8')+1e-6)).mean(0));B=nz(sum(w*nz(np.log(np.load(pick(t,T))['P'][...,1:].astype('f8')+1e-9)).mean(0) for t,w in SP)[rows]/sum(w for _,w in SP));po=PO[index[list(TABLES).index(T)]][rows];te=y<0;ps=po[:,1:].sum(1)/po.sum(1);cc=po[te,1:].sum(0)+1e-3;q=np.log(.9*cc/cc.sum()+.1/9)
    if DR:d=np.array(DR)-1;o=np.setdiff1d(np.arange(9),d);K2=B.copy();K2[:,o]=nz(K[:,o])+np.logaddexp.reduce(B[:,o],1)[:,None];K=K2
    for g in range(1,10):
        l=y==g
        if l.sum()<10 or PQ[list(TABLES).index(T)][-9:][g-1]<.3:continue
        r=[];sc=lambda a:(lambda G:(G[:,g-1]-np.logaddexp.reduce(np.delete(G,g-1,1),1),G[:,g-1]))(nz((1-a)*B+a*K+q));s0,l0=sc(0.);wt=lambda lp:(ps*(1-np.exp(lp)))[te];r.append((wauc(s0[l],s0[te],wt(l0)),l0[l]))
        for a in [1.]+WT:s,lp=sc(a);w=wt(lp);r.append((wauc(s[l],s[te],w),lp[l],wauc(s0[l],s0[te],w)))
        t=f'{T} G{g} base AUC {r[0][0].mean():.4f} log p {r[0][1].mean():+.3f} | KL alone {r[1][0].mean():.4f} {r[1][1].mean():+.3f} |'
        for a,(u,v,u0) in zip(WT,r[2:]):d,e=u-u0,v-r[0][1];ALL.setdefault(a,[]).append((d,e));PG.setdefault((g,a),[]).append((d,e));t+=f' {a:g}: AUC {d.mean():+.4f} +-{d.std()/len(d)**.5:.4f} log p {e.mean():+.3f} +-{e.std()/len(d)**.5:.3f} |'
        print(t,flush=True)
f=lambda v:(np.concatenate([x for x,_ in v]),np.concatenate([x for _,x in v]))
for (g,a),v in sorted(PG.items()):
    if a==WT[-1]:d,e=f(v);print(f'  G{g} weight {a:g}: rows {len(d)} AUC {d.mean():+.4f} +-{d.std()/len(d)**.5:.4f} log p {e.mean():+.3f} +-{e.std()/len(d)**.5:.3f}')
for a,v in ALL.items():d,e=f(v);print(f'ALL cells {len(v)} weight {a:g}: rows {len(d)} AUC {d.mean():+.5f} +-{d.std()/len(d)**.5:.5f} log p {e.mean():+.4f} +-{e.std()/len(d)**.5:.4f}')
