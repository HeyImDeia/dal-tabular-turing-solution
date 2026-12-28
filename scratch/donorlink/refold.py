"""Attribution models of a finished build (xgf.py and mlpm.py with NINE=1, saved in mdl/<TAG>) predict the query rows once more. While training, every query row belongs to one fold, and the model of a fold never saw simulated copies of the rows of this fold; every row was then scored by the model of its own fold only. A row that was in NO list of further real rows (augz<N>.npz of the training batches) was never the source of a copy and never a hidden or reference row of any batch, so the models of all folds are equally fair for it: such rows get the mean log probability of ALL folds (twice as many models, and together these have seen the copies of all source rows). Rows that were in a list keep the models of their own fold. No training, no labels.
usage: refold.py TREETAG|- NETTAGS(comma)|- T,T|all [check] -> scratch/g6hunt/pred/<TAG>f/<T>.npz (P = views x rows x 10, as before) ; check: with the old rule for all rows, only compares with the saved predictions ; env LKDIR (scratch/links/lkx), LK5 (folder of T36 T23 T06, scratch/links/lkx5)"""
import sys,os,json,time;import numpy as np
from pathlib import Path
from src.data import TABLES,read_table
from src.split import split
MD,PR=Path('scratch/donorlink/mdl'),Path('scratch/g6hunt/pred');ONE=None;LK,LK5=os.environ.get('LKDIR','scratch/links/lkx'),os.environ.get('LK5','scratch/links/lkx5')
# ONE = k: every row by the models of fold k only (foldlab.py, test on the labelled rows)
def sett(tag,T):
    """settings of the run that made the model of table T"""
    for f in sorted((MD/tag).glob('settings_*.json'),reverse=True):
        s=json.loads(f.read_text(encoding='utf-8'));t=s['tables'];t=t.split(',') if isinstance(t,str) else t
        if T in t:return s
    raise SystemExit(f'no settings for {tag} {T}')
def query(d,T):
    """all inputs of the query rows of one batch, split after split: cache columns, links, tokens, row inputs, raw cache columns"""
    a=[np.load(f'scratch/donorlink/xc/{d}8a/{T}_{r}.npz',allow_pickle=True) for r in range(4)];g=np.concatenate([v['g'] for v in a]);z=np.load(f'scratch/donorlink/ct/c9{d}/{T}.npz');assert (z['g']==g).all();r=z['r'];w=np.flatnonzero(g==99);assert (np.diff(r[w])>=0).all();h=Path(LK5 if T in('T36','T23','T06') else LK)/f'{d}_{T}.npy';glo=z['glo'];hi=glo.shape[1]-21
    return dict(V=np.concatenate([v['V'][0] for v in a])[w].astype('f2'),lk=np.load(h)[w] if h.exists() else None,tok=z['tok'][w],glo=glo[w],tab=z['tab'][w],r=r[w],H=glo[w][:,hi:hi+10]*5)
def trees(tag,T,Q,n,free,old):
    import xgboost as xg
    s=sett(tag,T);FO=s['par']['FOLDS'];sds=[int(v) for v in s['env'].get('SEEDS','0').split(',')];y=np.asarray(read_table(T).y)[split(read_table(T)).query];te=np.flatnonzero(y<=0);X=np.concatenate([np.hstack([q['V']]+([q['lk'].astype('f2')] if q['lk'] is not None else [])+[q['tok'].reshape(len(q['r']),-1),q['glo']]) for q in Q]).astype('f4');nv=len(X)//n;dq=xg.DMatrix(X);S=np.zeros((nv,n,10));W=np.zeros(n)
    for sd in sds:
        fo=np.full(n,-1);fo[te]=np.random.default_rng([sd,int(T[1:]),77]).permutation(len(te))%FO
        for k in range(FO):b=xg.Booster(model_file=str(MD/tag/f'{T}_{sd}_{k}.ubj'));b.set_param({'device':'cuda','nthread':2});m=(fo==k)|(fo<0)|(free&(not old)) if ONE is None else np.full(n,k==ONE);W+=m;p=np.log(b.predict(dq).reshape(nv,n,-1)+1e-7);S[:,m]+=np.concatenate([np.full((nv,n,1),-16.),p],2)[:,m]
    L=S/W[None,:,None];L-=np.logaddexp.reduce(L,2,keepdims=True);return np.exp(L).astype('f4')
def nets(tag,T,Q,n,free,old):
    import torch,torch.nn.functional as Fn
    s=sett(tag,T);z=torch.load(MD/tag/f'{T}.pt',map_location='cuda',weights_only=False);K,HID,LAY,SCL,SEED=z['K'],z['HID'],z['LAY'],z['SCL'],z['seed'];FO=int(s['env'].get('FOLDS',2));w=z['weights'];Wt,b=w[:LAY+1],w[LAY+1:2*LAY+2];N=w[2*LAY+2:4*LAY+2];a=w[4*LAY+2];sc=w[4*LAY+3] if SCL else None;assert len(w)==4*LAY+3+bool(SCL);ed=z['edges'];mu,sd,kp=z['mu'],z['sd'],z['keep'];y=np.asarray(read_table(T).y)[split(read_table(T)).query];te=np.flatnonzero(y<=0);fo=np.full(n,-1);fo[te]=np.random.default_rng([SEED,int(T[1:]),78]).permutation(len(te))%FO
    def net(x,H):
        if ed is not None:t=((x[...,None]-ed[0])/ed[1]).clamp(0,1)*2-1;x=torch.cat([x,t.flatten(-2)],-1)
        h=x if sc is None else x*sc
        for i in range(LAY):u=torch.baddbmm(b[i],h,Wt[i]);u=Fn.gelu(Fn.layer_norm(u,u.shape[-1:])*N[2*i]+N[2*i+1]);h=u if i==0 else h+u
        o=torch.baddbmm(b[LAY],h,Wt[LAY])+a*H;return torch.cat([torch.full_like(o[...,:1],-30.),o[...,1:]],-1)
    M=torch.stack([torch.tensor((fo<0)|(fo==m%FO)|(free&(not old)) if ONE is None else np.full(n,m%FO==ONE),device='cuda').float() for m in range(K)]);P=[];ed=None if ed is None else [torch.as_tensor(e,device='cuda') for e in ed];PB=2048 if ed is not None else 8192
    for q in Q:
        x=np.concatenate(([q['lk'].astype('f4')] if q['lk'] is not None else [])+[q['tok'].reshape(len(q['r']),-1),q['glo'],q['tab']],1).astype('f4').astype('f2');x=np.clip((x[:,kp].astype('f4')-mu[kp])/sd[kp],-5,5).astype('f2')
        for r in range(4):
            j=np.flatnonzero(q['r']==r);assert len(j)==n;o=[]
            with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
                for c in range(0,n,PB):l=torch.log_softmax(net(torch.tensor(x[j[c:c+PB]],device='cuda').float()[None].expand(K,-1,-1),torch.tensor(q['H'][j[c:c+PB]],device='cuda').float()[None]).float(),-1);m=M[:,c:c+PB];o.append((l*m[:,:,None]).sum(0)/m.sum(0)[:,None])
            P.append(torch.log_softmax(torch.cat(o),-1).cpu().numpy())
    return np.exp(np.stack(P)).astype('f4')
if __name__=='__main__':
    TR,NT,TB=sys.argv[1:4];old='check' in sys.argv[4:]
    for T in TABLES if TB=='all' else TB.split(','):
        t0=time.time();J=[(t,trees) for t in [TR] if t!='-']+[(t,nets) for t in NT.split(',') if t!='-'];J=[(t,f) for t,f in J if old or not (PR/(t+'f')/f'{T}.npz').exists()]
        if not J:continue
        D=[a.removeprefix('c9') for a in sett(J[0][0],T)['data'].split(';')]
        for t,_ in J:assert [a.removeprefix('c9') for a in sett(t,T)['data'].split(';')]==D,(t,T)
        n=len(split(read_table(T)).query);Q=[query(d,T) for d in D];E=set()
        for d in D:E|=set(np.load(f'scratch/donorlink/aug{d}.npz')[T+'_e'].tolist())
        free=np.ones(n,bool);free[list(E)]=False;t1=time.time();o=[]
        for t,f in J:
            P=f(t,T,Q,n,free,old);R=np.load(PR/t/f'{T}.npz')['P'];assert P.shape==R.shape,(P.shape,R.shape);d=np.abs(P-R);o.append(f'{t}: largest difference to the saved prediction in rows of a list {d[:,~free].max():.1e}, all rows {d.max():.1e}, mean {d.mean():.1e}')
            if not old:(PR/(t+'f')).mkdir(parents=True,exist_ok=True);np.savez_compressed(PR/(t+'f')/f'{T}.npz',P=P)
        print(T,'views',4*len(D),'rows',n,'never in a list',int(free.sum()),'|',' | '.join(o),f'| reading {t1-t0:.0f}s, all {time.time()-t0:.0f}s',flush=True)
