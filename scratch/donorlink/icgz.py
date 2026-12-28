"""Per-column conditional log densities under the trained generators G3, G6-G9 in disjoint worlds: context = rows of the mirrored world's copies (trained exactly on the context rows of the scored rows' fold, worlds.zctx). Same rows, order and output layout as icga.py.
usage: icgz.py OUT reps(comma) tables|all [shard/n] ; env GS MCZ (context rows, 2000) HALFDIR REPOFF POOLSET as for icga.py"""
import os
os.environ.setdefault('GS','3,6,7,8,9')
from scratch.donorlink.icga import *
from scratch.donorlink.worlds import zctx,ORDER
from scratch.donorlink.pools import regrid
MCZ=int(os.environ.get('MCZ','2000'))
def one(n,rep,OUT,reg,clf):
    f=OUTD/OUT/f'{n}_{rep}.npz'
    if f.exists():return
    try:f.parent.mkdir(parents=True,exist_ok=True);os.close(os.open(f.with_suffix('.claim'),os.O_CREAT|os.O_EXCL))
    except FileExistsError:return
    t0=time.time();p=table(n,rep);M,isc=p['M'],p['isc'];d=M.shape[1];R=np.zeros((len(M),len(GS),d),'f');t,cols=p['t'],p['cols'];num=list(t.num);ref=t.x.iloc[p['sr']][cols].reset_index(drop=True);nc=[]
    for c in(0,1):
        q=np.flatnonzero(p['ok']&(p['fold']==c));C=np.r_[np.arange(p['nA']),p['E'][p['Ef']==c]];assert not np.isin(q,C).any();S=[np.sort(M[C,j]) for j in range(d)]
        U=lambda X:np.column_stack([X[:,j] if isc[j] else ndtri(np.clip((np.searchsorted(S[j],X[:,j],'left')+np.searchsorted(S[j],X[:,j],'right'))/2/len(C),.4/len(C),1-.4/len(C))) for j in range(d)]);UQ=U(M[q])
        for z,g in enumerate(GS):
            x=zctx(n,g,rep,c);k=x['__k'].to_numpy();rg=np.random.default_rng([t.index,rep,c,g]);u=np.unique(k);i=np.sort(np.concatenate([rg.permutation(np.flatnonzero(k==v))[:MCZ//len(u)] for v in u]));x=x.iloc[i][cols].reset_index(drop=True)
            if g==6:x=regrid(x,ref,num)
            X=p['enc'](x);nc.append(len(X));R[q,z]=score(U(X),X,UQ,M[q],isc,S,reg,clf)
    np.savez_compressed(f,sz=p['sz'][1:]-p['nA'],ok=p['ok'][p['nA']:],gs=np.array(GS),PC=R[p['nA']:].astype('f2'));f.with_suffix('.claim').unlink();print(n,rep,'columns',d,'contexts',nc[:len(GS)],'rows',int(p['ok'].sum()),f'{time.time()-t0:.0f}s {torch.cuda.max_memory_allocated()/1e9:.1f}GB',flush=True)
if __name__=='__main__':
    OUT,reps,tb=sys.argv[1:4];TT=ORDER if tb=='all' else tb.split(',');i0,k=map(int,(sys.argv[4] if len(sys.argv)>4 else '0/1').split('/'));kw=dict(allow_auto_download=False,device='cuda',batch_size=1,random_state=0,n_jobs=1,norm_methods=['none'],use_amp=True,n_estimators=NEG,kv_cache=False);reg,clf=Reg(model_path=CK%'regressor',**kw),Clf(model_path=CK%'classifier',**kw)
    for n,r in [(n,int(r)) for n in TT for r in reps.split(',')][i0::k]:one(n,r,OUT,reg,clf)
