"""Attribution part KL: Kumo Tabular (open weights) with local contexts of finished simulated rows (klcore.py), no training. Reads the files of the build like xgf.py (evidence xc, sister tables and arithmetic LKDIR, inputs of the nets ct, sources vs/par), takes the NF inputs with the largest gain in small trees (first four batches), 63 bins per input.
ROUNDS rounds; round b uses four batches as pool (another four per round as far as there are any) and has its own grouping; queries = the test rows that may be synthetic (1 - p(real) above PS in the final file FIN) and the labelled synthetic rows, in VIEWS of the 16 views (4 batches x 4 splits) of the pool batches. The other rows need no attribution: klfill.py gives them the values of the other parts. Generators that the table does not hold (presence below PMIN in post10_<PFU>) are not in the contexts and get probability 0.
A test row is never in a context; copies made from the test rows of a group are left out of its context.
Twin batches (number 500 and up: hidden samples are made-up real rows, no link inputs): with one of them in the list the link inputs are left out for all batches. Twin rows have no named sources, so they are not thinned; with both kinds in one pool every class has the same share of twin rows (as many as normal ones after thinning, if there are enough), NB = batches per round (both kinds: 8, first the normal ones, then their twins).
usage (from the project folder): klatt.py TAG "z232;z235;.." T,T ; env FIN=NX18 PFU=NX18c LKDIR SIZE=medium NGRP=32 CTX=12000 COPIES=4 ROUNDS=4 VIEWS=16 NF=100 PMIN=.3 PS=.01 SEED=0 NB=4
-> scratch/donorlink/kl/<TAG>/<T>.npz (rows = positions in the query list, P = views x rows x 9). Finished tables are skipped, finished rounds of an interrupted table are kept in <TAG>/tmp. Then klfill.py."""
import sys,os,time,gc,warnings;warnings.filterwarnings('ignore')
import numpy as np
from pathlib import Path
E=lambda k,v:type(v)(os.environ.get(k,v))
SIZE,K,M,V,B,NV,NF,PMIN,SEED,PS=E('SIZE','medium'),E('NGRP',32),E('CTX',12000),E('COPIES',4),E('ROUNDS',4),E('VIEWS',16),E('NF',100),E('PMIN',.3),E('SEED',0),E('PS',.01);NB=E('NB',4);twin=lambda d:int(d[1:])>=500;LINKS=True;LK=Path(os.environ.get('LKDIR','scratch/links/lkx'))
def load(d,T,cols=None):
    """one batch as xgf.load: simulated rows (inputs, class, sources) and the test rows of the four splits; only the inputs cols (order of cols)"""
    from scratch.donorlink.g8ok import keep
    a=[np.load(f'scratch/donorlink/xc/{d}8a/{T}_{r}.npz',allow_pickle=True) for r in range(4)];g=np.concatenate([v['g'] for v in a]).astype(int);k=np.concatenate([v['k'] for v in a]);s=np.repeat(np.arange(4),[len(v['g']) for v in a]);n=len(g);O=[];o=0
    def part(x):
        nonlocal o
        w=x.shape[1]
        if cols is None:O.append(x.astype('f2',copy=False))
        else:q=np.flatnonzero((cols>=o)&(cols<o+w));O.append((q,x[:,cols[q]-o].astype('f2')))
        o+=w
    part(np.concatenate([v['V'][0].astype('f2') for v in a]));del a;h=LK/f'{d}_{T}.npy'
    if not LINKS:pass
    elif h.exists():part(np.load(h,mmap_mode='r'))
    else:assert not (Path('scratch/links/lk')/f'{T}.on').exists() and not any(LK.glob(f'z*_{T}.npy')),f'extra inputs missing: {h}'
    z=np.load(f'scratch/donorlink/ct/c9{d}/{T}.npz');assert (z['g']==g).all();part(z['tok'].reshape(n,-1));part(z['glo'])
    if cols is None:X=np.concatenate(O,1)
    else:
        X=np.empty((n,len(cols)),'f2')
        for q,x in O:X[:,q]=x
    del O;assert len(X)==n;P=np.load(f'scratch/donorlink/vs/par/{d}_{T}.npz');P=np.concatenate([P[f'p{r}'] for r in range(4)]);w=np.flatnonzero((g<99)&(g>0)&keep(d+'8a',T,g,k));return X[w],g[w],P[w],[X[(g==99)&(s==r)] for r in range(4)]
def run(T,Mo,TAG,SPEC,pred):
    import torch
    from src.data import TABLES,read_table
    from src.split import split
    import klcore as C
    out=pred/f'{T}.npz'
    if out.exists():return 'done before'
    from scratch.donorlink.cbase import index
    t0=time.time();t=read_table(T);q=np.asarray(split(t).query);n=len(q);nref=len(t.x)-n;y0=np.asarray(t.y)[q];po=np.load(f"scratch/donorlink/final_{os.environ['FIN']}.npz")['PO'][index[list(TABLES).index(T)]];assert len(po)==n;rows=np.flatnonzero((y0>0)|((y0<0)&(1-po[:,0]/po.sum(1)>PS)));pr=np.load(f"scratch/donorlink/post10_{os.environ['PFU']}.npz")['Q'][list(TABLES).index(T)][-9:]>=PMIN;ds=[d for d in SPEC.split(';') if Path(f'scratch/donorlink/xc/{d}8a/{T}_0.npz').exists()]
    if not ds:return 'no data'
    global LINKS;LINKS=not any(twin(d) for d in ds);st=pred/'tmp';st.mkdir(exist_ok=True);D={};cols=ed=None;R=[];nb=min(NB,len(ds))
    for b in range(B):
        f=st/f'{T}_{b}.npy'
        if f.exists():R.append(np.load(f));continue
        use=[ds[(nb*b+i+(b*nb)//len(ds))%len(ds)] for i in range(nb)] if len(ds)>nb else ds;use=list(dict.fromkeys(use))
        if cols is None:   # inputs and bins from a sample of the first four batches, the same after an interruption
            r=np.random.default_rng([5,SEED]);X,Y=[],[]
            for d in ds[:nb]:z=load(d,T);i=np.sort(r.permutation(len(z[1]))[:90000//nb]);X.append(z[0][i]);Y.append(z[1][i]);del z;gc.collect()
            X=np.concatenate(X);Y=np.concatenate(Y);e=C.edges(X[r.permutation(len(Y))[:20000]]);cl=np.unique(Y);cols=C.rank(C.binned(X,e),np.searchsorted(cl,Y),len(cl))[:NF];ed=[e[c] for c in cols];print(' ',T,'inputs',X.shape[1],'used',len(cols),'first ten',cols[:10].tolist(),f'{time.time()-t0:.0f}s',flush=True);del X,Y;gc.collect();torch.cuda.empty_cache()
        for d in [d for d in D if d not in use]:del D[d]
        for d in use:
            if d not in D:z=load(d,T,cols);D[d]=(C.binned(z[0],ed),z[1],z[2],[C.binned(v,ed) for v in z[3]]);gc.collect()
        X=np.concatenate([D[d][0] for d in use]);y=np.concatenate([D[d][1] for d in use]);P=np.concatenate([D[d][2] for d in use]).copy();ki=np.concatenate([np.full(len(D[d][1]),twin(d)) for d in use]);w=pr[y-1];X,y,P,ki=X[w],y[w],P[w],ki[w];w=np.flatnonzero(ki);P[w,0]=n+np.arange(len(w));P[w,1]=-1;nq=n+len(w)
        if ki.any() and not ki.all():
            r=np.random.default_rng([21,SEED,b]);a=np.flatnonzero(~ki);a=a[C.thin(y[a],P[a],V,nref,r)];k=np.zeros(len(y),bool);k[a]=True
            nn=np.bincount(y[a],minlength=10);nt=np.bincount(y[ki],minlength=10);sh=min(1.,min(nt[g]/nn[g] for g in np.unique(y)))
            for g in np.unique(y):w=np.flatnonzero(ki&(y==g));k[r.permutation(w)[:int(sh*nn[g])]]=True
            X,y,P=X[k],y[k],P[k]
        vs=[(d,s) for s in range(4) for d in use];vs=[vs[i] for i in sorted(np.random.default_rng([13,SEED,b]).permutation(len(vs))[:NV])];XQ=np.concatenate([D[d][3][s][rows] for d,s in vs]);own=np.c_[np.tile(rows,len(vs)),np.full(len(rows)*len(vs),-1)];lg=[];p=C.local(Mo,X,y,P,XQ,own,nq,nref,10*SEED+b,K=K,M=M,V=V,log=lg).reshape(len(vs),len(rows),9);np.save(f,p);R.append(p);print(' ',T,'round',b,'batches',','.join(use),'views',len(vs),lg[0],f'{time.time()-t0:.0f}s',flush=True)
    p=np.concatenate(R);np.savez_compressed(out,P=p.astype('f4'),rows=rows);[(st/f'{T}_{b}.npy').unlink(missing_ok=True) for b in range(B)];return f'rows {len(rows)} of {n} inputs {len(cols) if cols is not None else 0} generators {(np.flatnonzero(pr)+1).tolist()} views {len(p)} links {LINKS} {time.time()-t0:.0f}s'
if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).parent));import klcore as C
    TAG,SPEC,TB=sys.argv[1:4];pred=Path('scratch/donorlink/kl')/TAG;pred.mkdir(parents=True,exist_ok=True)
    try:from scratch.donorlink import savem as SM;SM.settings(TAG,data=SPEC,tables=TB,model=f'Kumo Tabular {SIZE}',weights=C.SHA[SIZE],package='structured-data-models 0.3.0',par=dict(NGRP=K,CTX=M,COPIES=V,ROUNDS=B,VIEWS=NV,NF=NF,PMIN=PMIN,PS=PS,SEED=SEED,NB=NB,FIN=os.environ['FIN'],LKDIR=str(LK),PFU=os.environ['PFU']))
    except Exception as e:print('settings not written:',e)
    t0=time.time();Mo=C.model(SIZE);print(f'KL {TAG} size {SIZE} groups {K} context {M} copies {V} rounds {B} views {NV} inputs {NF} seed {SEED} batches {SPEC}',flush=True)
    for T in TB.split(','):print(T,run(T,Mo,TAG,SPEC,pred),f'total {time.time()-t0:.0f}s',flush=True)
    print('KLATTDONE')
