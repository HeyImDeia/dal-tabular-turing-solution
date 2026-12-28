"""Shared data preparation for reference-based evidence with an enlarged reference: context = half A of the reference reals + one fold of the confidently real test rows (augsel.py).
prep(n, rep) -> dict: M (all rows as floats: A, query, B, h, g3, g6..g9 as in icd.py/pcd2.py), nA, sz, isc, side, ok (rows that are scored), fold (context fold used for each scored row), E (positions in M of the added test rows), Ef (their folds).
No row is ever scored with a context that contains it. Simulator pools are thinned: half split rep uses the pool rows with index % 2 == rep % 2 (all rows with POOLALL=1). HALFDIR selects the folder of the copying generators."""
import os,numpy as np,pandas as pd
from pathlib import Path
SEL=os.environ.get('AUG','aug1');HD=Path('scratch/donorlink/sim')/os.environ.get('HALFDIR','half6');PA=bool(os.environ.get('POOLALL'))
FQ=bool(os.environ.get('FULLQ'));FOLDS=(0,1,2) if FQ else (0,1)
def inctx(Ef,c):return (Ef==c)|(c==2)
def fullq(ok,fold,sz,E,Ef):
    """FULLQ=1: only the query rows are scored, with all reference reals as context plus all confident test rows (fold 2) or, for a confident row itself, the other fold"""
    if FQ:ok=np.zeros(len(ok),bool);ok[sz[1]:sz[2]]=True;fold=np.full(len(fold),2);fold[E]=1-Ef
    return ok,fold
def prep(n,rep):
    from src.data import read_table
    from src.split import split
    from scratch.donorlink.pools import frame
    from scratch.donorlink.half2 import halves_of,ncard
    t=read_table(n);s=split(t);cols=list(t.x.columns);num=list(t.num);ref=t.x.iloc[np.sort(s.ref)][cols].reset_index(drop=True);ia,ib=halves_of(n,rep,len(ref));h=pd.read_parquet(HD/f'{n}_{rep}.parquet');P=[ref.iloc[ia],t.x.iloc[s.query][cols],ref.iloc[ib]]+[h[cols]]+[frame(n,g,cols,ref,num,rep=rep)[cols] for g in(3,6,7,8,9)]
    sz=np.cumsum([0]+[len(x) for x in P]);D=pd.concat(P,ignore_index=True);hi=[c for c in t.cat if ncard(ref[c])>10];isc=np.array([c in t.cat and c not in hi for c in cols]);M=np.column_stack([D[c].to_numpy(float) if c in num else pd.factorize(D[c].astype(str),sort=True)[0].astype(float) for c in cols]);nA=len(ia)
    cut=__import__('scratch.donorlink.cuts',fromlist=['load']).load(n)[:len(cols)]>0;O=list(t.num)+list(t.cat);side=np.array([cut[O.index(c)] for c in cols]);a=np.load(f'scratch/donorlink/{SEL}.npz');E=nA+a[n+'_e'];Ef=a[n+'_f'];rg=np.random.default_rng([rep,t.index,41]);fold=rg.integers(0,2,len(M));fold[E]=1-Ef;ok=np.ones(len(M),bool);ok[:nA]=False
    from scratch.donorlink.worlds import is_z,zfold
    if is_z():  # every simulated row is scored with the context fold its generator has not seen
        fold[sz[3]:sz[4]]=h['__c'].to_numpy()
        for i,g in enumerate((3,6,7,8,9)):fold[sz[4+i]:sz[5+i]]=zfold(n,g,rep)
    elif not PA:
        for i in range(4,9):ix=np.arange(sz[i],sz[i+1]);ok[ix]=(np.arange(len(ix))%2)==rep%2
    if os.environ.get('ONLYG'):  # score only the pool rows of these generators
        w=np.zeros(len(M),bool)
        for g in os.environ['ONLYG'].split(','):i=4+(3,6,7,8,9).index(int(g));w[sz[i]:sz[i+1]]=True
        ok&=w
    ok,fold=fullq(ok,fold,sz,E,Ef);return dict(t=t,cols=cols,M=M,nA=nA,sz=sz,isc=isc,side=side,ok=ok,fold=fold,E=E,Ef=Ef)
