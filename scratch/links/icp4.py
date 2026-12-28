"""Sister context (icp3.py) once more for the category columns with more than ten levels: icga.py and icp3.py treat such a column as a NUMBER in alphabetical order, here it is a class (TabICL v2, hierarchical above ten classes). Same context rows, scored rows, order and layout; only these columns are computed (PC = NaN elsewhere).
MODE=C: inputs as before ; MODE=D: one further input per level of the other many-level columns. SRC=sis: context with the real rows of the linked tables, sources GS (0,1,4,2,5) ; SRC=own: contexts as icga.py / icgz.py (rows of this table only), all ten sources.
-> dens/OUT/<T>_<r>.npz (sz, ok, gs, PC, hi). usage: icp4.py OUT reps(comma) tables ; env as icp3.py"""
import os
os.environ.setdefault('GS','0,1,4,2,5')
from scratch.links.icp3 import *
MODE,SRC=os.environ.get('MODE','C'),os.environ.get('SRC','sis')
def cls(UC,MC,UQ,MQ,isc,hi,s,j,clf):
    """log density ratio of column j as a class ; s = sorted reference codes of the column"""
    lv=np.unique(s);nQ,d=MQ.shape;m=len(UC);X={}
    for k in range(d):
        if k==j:continue
        v=np.r_[UC[:,k],UQ[:,k]];X[f'c{k}']=pd.Series(v).astype(int).astype(str).astype('category') if isc[k] else v
        if MODE=='D' and k in hi:
            w=np.r_[MC[:,k],MQ[:,k]]
            for l in np.unique(MC[:,k]):X[f'l{k}_{int(l)}']=(w==l).astype(float)
    X=pd.DataFrame(X);f=lambda x:np.searchsorted(lv,x).clip(0,len(lv)-1);y,yq=f(MC[:,j]),f(MQ[:,j]);g0=np.bincount(f(s),minlength=len(lv))+.5;g0=g0/g0.sum();p=np.zeros((nQ,len(lv)))
    if len(np.unique(y))<2:p[:,y[0]]=1
    else:clf.fit(X.iloc[:m],y);p[:,clf.classes_.astype(int)]=clf.predict_proba(X.iloc[m:])
    K=(p*m+3*g0)/(m+3);o=np.log(K[np.arange(nQ),yq])-np.log(g0[yq]);o[~np.isin(MQ[:,j],lv)]=0;return o
def one4(n,rep,OUT,clf):
    f=OUTD/OUT/f'{n}_{rep}.npz'
    if f.exists():return
    from scratch.donorlink.augctx import inctx,FOLDS
    t0=time.time();p=table(n,rep);M,isc,cols=p['M'],p['isc'],p['cols'];d=M.shape[1];hi=[cols.index(c) for c in p['hi']];gs=GS if SRC=='sis' else list(range(10));R=np.full((len(M),len(gs),d),np.nan,'f');ex=0
    if SRC=='sis':PL=pool(n);miss=PL['__miss'].to_numpy();MISS=[c for c in cols if (miss==c).any()];assert not set(MISS)&set(p['hi']),MISS
    else:
        from scratch.donorlink.worlds import zctx
        from scratch.donorlink.pools import regrid
        ref=p['t'].x.iloc[p['sr']][cols].reset_index(drop=True)
    for c in FOLDS:
        q=np.flatnonzero(p['ok']&(p['fold']==c));C=np.r_[np.arange(p['nA']),p['E'][inctx(p['Ef'],c)]];assert not np.isin(q,C).any();H=own=p['D'].iloc[C].reset_index(drop=True);mm=np.full(len(own),'',object)
        if SRC=='sis':k=~shared(n,own);X_=fill(PL[k].copy(),own,MISS,p['t'],[7,rep,c]);H=pd.concat([own,X_[cols]],ignore_index=True);mm=np.r_[mm,miss[k]];ex=int(k.sum())
        MH=p['enc'](H);S=[np.sort(MH[mm!=cols[j],j]) for j in range(d)];L=[len(s) for s in S]
        U=lambda X:np.column_stack([X[:,j] if isc[j] else ndtri(np.clip((np.searchsorted(S[j],X[:,j],'left')+np.searchsorted(S[j],X[:,j],'right'))/2/L[j],.4/L[j],1-.4/L[j])) for j in range(d)]);UQ=U(M[q])
        for z,g in enumerate(gs):
            if g in(0,1,2,4,5):X=(ctx2 if SRC=='sis' else context)(p['t'],g,H,p['sr'],p['hi'],p['side'],MC,100*rep+c)
            else:x=zctx(n,g,rep,c);k_=x['__k'].to_numpy();r=np.random.default_rng([p['t'].index,rep,c,g]);u=np.unique(k_);i=np.sort(np.concatenate([r.permutation(np.flatnonzero(k_==v))[:3000//len(u)] for v in u]));X=x.iloc[i][cols].reset_index(drop=True);X=regrid(X,ref,list(p['t'].num)) if g==6 else X
            X=p['enc'](X);X=X if len(X)<=4000 else X[np.sort(np.random.default_rng(3).permutation(len(X))[:4000])];UX=U(X)
            for j in hi:R[q,z,j]=cls(UX,X,UQ,M[q],isc,hi,S[j],j,clf)
    f.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,sz=p['sz'][1:]-p['nA'],ok=p['ok'][p['nA']:],gs=np.array(gs),PC=R[p['nA']:].astype('f2'),hi=np.array(hi));print(n,rep,MODE,SRC,'columns',[cols[j] for j in hi],'levels',[len(np.unique(S[j])) for j in hi],'reference',len(C),'+',ex,'rows',int(p['ok'].sum()),f'{time.time()-t0:.0f}s {torch.cuda.max_memory_allocated()/1e9:.1f}GB',flush=True)
if __name__=='__main__':
    OUT,reps,tb=sys.argv[1:4];clf=Clf(model_path=CK%'classifier',allow_auto_download=False,device='cuda',batch_size=1,random_state=0,n_jobs=1,norm_methods=['none'],use_amp=True,n_estimators=NEG,kv_cache=False)
    for n in tb.split(','):
        for r in reps.split(','):one4(n,int(r),OUT,clf)
