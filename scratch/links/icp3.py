"""Per-column conditional densities under the reals and the copying generators (as icga.py) with the real rows of the sister tables as further reference rows (pool.py): context reals = half A + context fold of confident test rows + sister rows that are not among them.
Same rows, order and layout as icga.py: dens/OUT/<T>_<r>.npz (sz, ok, gs, PC). Columns without a partner in a sister table use only rows that have the column.
Values of missing columns are drawn from the context rows only (icp2.py), categories of the sister rows are translated with the exact maps (poolx.py).
usage: icp3.py OUT reps(comma) tables [shard/n] ; env as icga.py, GS=0,1,4,2,5"""
import os
os.environ.setdefault('GS','0,1,4,2,5')
from scratch.donorlink.icga import *
from scratch.links.pool import draw
from scratch.links.poolx import pool,shared
def ctx2(t,g,H,ref_idx,hi,side,n,seed):
    """as icga.context; G4 and G5 learn from samples of the size of the hidden sample"""
    if g!=5:return context(t,g,H,ref_idx,hi,side,n,seed)
    r=np.random.default_rng([seed,t.index,55]);o=[];m=min(len(H),hs(t))
    for k in range(8):
        S=H.iloc[np.sort(r.choice(len(H),m,replace=False))].reset_index(drop=True)
        if os.environ.get('VL'):
            from scratch.donorlink.vlev import sizes,apply as vapply,merge as vmerge
            for c in t.cat:S[c]=vapply(S[c],sizes(S[c]),r)
        x=g5ctx(t,S,ref_idx,list(H.columns),n//24+1,seed+k)
        if os.environ.get('VL'):
            for c in t.cat:x[c]=vmerge(x[c])
        o.append(x)
    return pd.concat(o,ignore_index=True)
def fill(X,own,MISS,t,seed):
    """values of the columns a sister lacks, drawn from similar rows of the CONTEXT only (pool.py drew them from all visible reals, also from the rows to be judged: a leak, Dec 25)"""
    num=list(t.num);full=X[X['__miss']=='']
    for c in MISS:
        w=(X['__miss']==c).to_numpy()
        if w.any():X.loc[w,c]=draw(X[w],c,pd.concat([own[list(t.x.columns)],full[list(t.x.columns)]],ignore_index=True),num,int(np.random.default_rng(seed+[MISS.index(c)]).integers(1<<31)))
        if c in num:X[c]=X[c].astype(float).round(6)
    return X
def one(n,rep,OUT,reg,clf):
    f=OUTD/OUT/f'{n}_{rep}.npz'
    if f.exists():return
    t0=time.time();p=table(n,rep);M,isc,cols=p['M'],p['isc'],p['cols'];d=M.shape[1];R=np.zeros((len(M),len(GS),d),'f');PL=pool(n);miss=PL['__miss'].to_numpy();MISS=[c for c in cols if (miss==c).any()]
    from scratch.donorlink.augctx import inctx,FOLDS
    for c in FOLDS:
        q=np.flatnonzero(p['ok']&(p['fold']==c));C=np.r_[np.arange(p['nA']),p['E'][inctx(p['Ef'],c)]];assert not np.isin(q,C).any();own=p['D'].iloc[C].reset_index(drop=True);k=~shared(n,own);X_=fill(PL[k].copy(),own,MISS,p['t'],[7,rep,c]);HA=pd.concat([own,X_[cols]],ignore_index=True);mm=np.r_[np.full(len(own),'',object),miss[k]]
        for z,g in enumerate(GS):
            for part in ['']+MISS:
                # '' = all columns every row has; otherwise the one column that some sister rows lack
                J=[j for j in range(d) if (cols[j] not in MISS if part=='' else cols[j]==part)];H=HA if part=='' else HA[mm!=part].reset_index(drop=True);MH=p['enc'](H);S=[np.sort(MH[:,j] if cols[j] not in MISS or part!='' else MH[mm!=cols[j],j]) for j in range(d)];L=[len(s) for s in S]
                U=lambda X:np.column_stack([X[:,j] if isc[j] else ndtri(np.clip((np.searchsorted(S[j],X[:,j],'left')+np.searchsorted(S[j],X[:,j],'right'))/2/L[j],.4/L[j],1-.4/L[j])) for j in range(d)])
                X=p['enc'](ctx2(p['t'],g,H,p['sr'],p['hi'],p['side'],MC,100*rep+c));X=X if len(X)<=4000 else X[np.sort(np.random.default_rng(3).permutation(len(X))[:4000])];R[np.ix_(q,[z],J)]=score2(U(X),X,U(M[q]),M[q],isc,S,reg,clf,J)[:,None][:,:,J]
    f.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,sz=p['sz'][1:]-p['nA'],ok=p['ok'][p['nA']:],gs=np.array(GS),PC=R[p['nA']:].astype('f2'));print(n,rep,'columns',d,'reference',len(C),'+',int(k.sum()),'rows',int(p['ok'].sum()),f'{time.time()-t0:.0f}s {torch.cuda.max_memory_allocated()/1e9:.1f}GB',flush=True)
def score2(UC,MCx,UQ,MQ,isc,sortR,reg,clf,J):
    """icga.score for the columns J only"""
    O=np.zeros((len(MQ),MQ.shape[1]),'f')
    for j in J:
        o=[k for k in range(MQ.shape[1]) if k!=j];w=np.r_[j,o];O[:,j]=score1(UC[:,w],MCx[:,w],UQ[:,w],MQ[:,w],np.asarray(isc)[w],[sortR[k] for k in w],reg,clf)
    return O
def score1(UC,MCx,UQ,MQ,isc,sortR,reg,clf):
    """icga.score for the first column"""
    nQ,d=MQ.shape;m=len(UC);s=sortR[0];lv=np.unique(s);nR=len(s)
    if len(lv)<2:return np.zeros(nQ,'f')
    X=pd.DataFrame(np.vstack([UC[:,1:],UQ[:,1:]]))
    for q in range(1,d):
        if isc[q]:X[q-1]=X[q-1].astype(int).astype(str).astype('category')
    if isc[0] or len(lv)<=10:
        f=lambda x:np.searchsorted(lv,x).clip(0,len(lv)-1) if isc[0] else np.abs(x[:,None]-lv[None]).argmin(1);y,yq=f(MCx[:,0]),f(MQ[:,0]);g0=np.bincount(f(s),minlength=len(lv))+.5;g0=g0/g0.sum();p=np.zeros((nQ,len(lv)))
        if len(np.unique(y))<2:p[:,y[0]]=1
        else:clf.fit(X.iloc[:m],y);p[:,clf.classes_.astype(int)]=clf.predict_proba(X.iloc[m:])
        K=(p*m+3*g0)/(m+3);o=np.log(K[np.arange(nQ),yq])-np.log(g0[yq])
        if isc[0]:o[~np.isin(MQ[:,0],lv)]=0
        return o
    a,b=np.searchsorted(s,MQ[:,0],'left')/nR,np.searchsorted(s,MQ[:,0],'right')/nR;c=(a+b)/2;w=np.maximum(b-a,2*HW);lo=np.clip(c-w/2,0,1-w);hi_=lo+w;reg.fit(X.iloc[:m],UC[:,0]);Q=np.sort(reg.predict(X.iloc[m:],output_type='quantiles',alphas=list(AL)),1);r_=np.arange(nQ)
    def F(z):
        k=(Q<=z[:,None]).sum(1);l=np.clip(k-1,0,len(AL)-1);h=np.clip(k,0,len(AL)-1);q0,q1=Q[r_,l],Q[r_,h];v=np.where(q1>q0,(z-q0)/np.maximum(q1-q0,1e-9),.5).clip(0,1);return np.where(k==0,AL[0]*np.exp(np.clip(z-Q[:,0],-8,0)*3),np.where(k==len(AL),1-(1-AL[-1])*np.exp(-np.clip(z-Q[:,-1],0,8)*3),AL[l]+v*(AL[h]-AL[l])))
    z0=np.where(lo<=.2/nR,-9,ndtri(np.clip(lo,1e-6,1-1e-6)));z1=np.where(hi_>=1-.2/nR,9,ndtri(np.clip(hi_,1e-6,1-1e-6)));P=np.maximum(F(z1)-F(z0),0);return np.log((P*m+3*w)/(m+3))-np.log(w)
if __name__=='__main__':
    OUT,reps,tb=sys.argv[1:4];TT=tb.split(',');i0,k=map(int,(sys.argv[4] if len(sys.argv)>4 else '0/1').split('/'));kw=dict(allow_auto_download=False,device='cuda',batch_size=1,random_state=0,n_jobs=1,norm_methods=['none'],use_amp=True,n_estimators=NEG,kv_cache=False);reg,clf=Reg(model_path=CK%'regressor',**kw),Clf(model_path=CK%'classifier',**kw)
    J=[(n,int(r)) for r in reps.split(',') for n in TT]
    for n,r in J[i0::k]:one(n,r,OUT,reg,clf)
