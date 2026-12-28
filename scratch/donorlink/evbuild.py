"""CPU cache of encoded rows for fine-tuning with exact-structure evidence: per table and half split r, all context-side rows (reals of B_r, copying generators fitted on B_r, every smooth-generator fit) and the query rows, in four views (raw, raw+power, rank, rank+power), standardised as in ft2.build2.
Columns: encoded table | densities | count likelihoods | evidence. usage: evbuild.py OUTDIR [tables] [n_jobs]"""
import sys,os,time,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from pathlib import Path
from joblib import Parallel,delayed
CP=(1,2,4,5);SM=(3,6,7,8,9);ROOT=Path('scratch/donorlink/xc')
def make(T,out,reps=range(4)):
    import warnings;warnings.filterwarnings('ignore')
    from sklearn.preprocessing import PowerTransformer
    from src.data import read_table
    from src.split import split
    from scripts.t2_0952.tabicl_replicas import encode_table
    from scratch.donorlink.pools import frame
    from scratch.donorlink.half2 import halves_of,OUT as HALF
    from scratch.donorlink.matched10 import Atoms,ends,dens,feat
    from scratch.donorlink.evx import extra,snapfix
    from scratch.donorlink.evx2 import extra2
    from scratch.donorlink.evx3 import extra3,snap3,g5free
    EV=os.environ.get('EVX','3')
    t=read_table(T);s=split(t);sr=np.sort(s.ref);cols=list(t.x.columns);num=list(t.num);ref=t.x.iloc[sr][cols].reset_index(drop=True);q=t.x.iloc[s.query][cols].reset_index(drop=True);Fr,fit={},{}
    MK={};isz=os.environ.get('POOLSET','')[:1]=='z'
    def pools_(rep):
        for a in SM:f=frame(T,a,cols,ref,num,rep=rep);k=f['__k'].to_numpy();Fr[a]=(snap3 if EV=='3' else snapfix)(t,sr,f,a,k)[cols];fit[a]=k if rep is not None else pd.factorize(k,sort=True)[0];MK[a]=ends(Fr[a].assign(__k=fit[a]),num) if a in(6,7) and num else None
    if not isz:pools_(None)
    for r in reps:
        p=out/f'{T}_{r}.npz'
        if p.exists():continue
        if isz:pools_(r)
        ia,ib=halves_of(T,r,len(ref));h=pd.read_parquet(HALF/f'{T}_{r}.parquet');hg=h['__g'].to_numpy();dz=dens(T,r);L=[ref.iloc[ib]];g=[np.zeros(len(ib),int)];k=[np.full(len(ib),-1)];E=[dz['B']];M=[None]
        for a in CP:
            w=np.flatnonzero(hg==a);x=h.iloc[w][cols].reset_index(drop=True);L.append(x if a!=5 or os.environ.get('G5FILE') else g5free(t,ref,sr,r,cols) if EV=='3' else snapfix(t,sr,x,5,seed=r));g.append(np.full(len(w),a));k.append(np.full(len(w),-1));E.append(dz['h'][w]);M.append(None)
        for a in SM:L.append(Fr[a]);g.append(np.full(len(Fr[a]),a));k.append(fit[a]);E.append(dz[f'g{a}']);M.append(MK[a])
        L.append(q);g.append(np.full(len(q),99));k.append(np.full(len(q),-1));E.append(dz['q']);M.append(None);C=[np.zeros((len(x),0)) for x in L]
        if num:
            at=Atoms(ref.iloc[ia],num);R=[at.raw(x,m) for x,m in zip(L,M)];at.fit({int(a[0]):z for a,z in zip(g[:-1],R[:-1])});C=[at.ll(*z) for z in R];C=[np.maximum(z-z.max(1,keepdims=True),-12)[:,[1,3,5,6,7,8,9]] for z in C]
        AL=pd.concat(L,ignore_index=True);X=extra(t,sr,AL) if EV=='1' else (extra3 if EV=='3' else extra2)(t,sr,AL,ref.iloc[ia]);g,k=np.concatenate(g),np.concatenate(k);X=X[[c for c in X.columns if X[c][g<99].std()>0]];ex=np.column_stack([np.vstack([feat(e) for e in E]),np.vstack(C),X.to_numpy(float)]);V=[];rg=np.random.default_rng([t.index,r]);w=np.concatenate([rg.choice(np.flatnonzero(g==a),400) for a in range(10)])
        for mode in('raw','rank'):
            Z=np.column_stack([np.vstack(encode_table([ref]+L,t,mode,len(ref))[1:]),ex]).astype(float);mu,sd=Z[w].mean(0),Z[w].std(0)+1e-9;Z=(Z-mu)/sd;V.append(np.clip(Z,-60,60).astype('f2'));lo,hi=Z[w].min(0),Z[w].max(0);pt=PowerTransformer().fit(Z[w]);V.append(np.clip(np.nan_to_num(pt.transform(np.clip(Z,lo,hi))),-60,60).astype('f2'))
        np.savez(p,V=np.stack(V),g=g,k=k,nx=X.shape[1],names=np.array(list(X.columns)))
    return T
if __name__=='__main__':
    from src.data import TABLES
    out=ROOT/sys.argv[1];out.mkdir(parents=True,exist_ok=True);TB=sys.argv[2].split(',') if len(sys.argv)>2 and sys.argv[2]!='all' else list(TABLES);nj=int(sys.argv[3]) if len(sys.argv)>3 else 7;t0=time.time()
    for T in Parallel(n_jobs=nj,return_as='generator_unordered')(delayed(make)(T,out) for T in TB):print(T,f'{time.time()-t0:.0f}s',flush=True)
