"""Detector part KD: Kumo Tabular (open weights, klcore.py) as a last-stage model with ten classes (real and the nine generators), no training. Reads the files of the build like xgf.py with NINE=0 (evidence xc, extra inputs LKDIR, inputs of the nets ct, sources vs/par), takes the NF inputs with the largest gain in small trees (first four batches, for every fold without its rows and their copies), 63 bins per input.
Context: NC simulated rows per generator (random, no copies of a test row of the same fold) + every real row once: reference reals (class 0 of the cache, one random batch of the round) and the test rows of the other folds, each with its probability of being real (posterior PFU; hold-out reals 1), one random view. The reference rows stand in another order in every batch; their row numbers come from the function that built the worlds (zc2.halves).
FO folds of the test rows as in xgf.py: a row is judged only by contexts without rows of its fold and without copies of them. Labelled rows are in no context. ROUNDS rounds with NB batches each, CTXS contexts per round and fold, VIEWS views (batch x split) of the query rows. Every class has equal weight in the output (divided by its number of context rows).
usage (from the project folder): kldet.py TAG "z232;z235;.." T,T ; env PFU=k2 (posterior file as for the final detectors, mklists.py) LKDIR SIZE=medium NC=1000 CTXS=8 ROUNDS=2 NB=4 VIEWS=16 NF=100 FO=4 SEED=0
-> scratch/donorlink/kl/<TAG>/<T>.npz (P = views x query rows x 10, rows = all). Finished tables are skipped, finished rounds of an interrupted table are kept in <TAG>/tmp. Then klfill.py."""
import sys,os,time,gc,warnings;warnings.filterwarnings('ignore')
import numpy as np
from pathlib import Path
E=lambda k,v:type(v)(os.environ.get(k,v))
SIZE,NC,CX,B,NB,NV,NF,FO,SEED=E('SIZE','medium'),E('NC',1000),E('CTXS',8),E('ROUNDS',2),E('NB',4),E('VIEWS',16),E('NF',100),E('FO',4),E('SEED',0);LK=Path(os.environ.get('LKDIR','scratch/links/lkx'))
def load(d,T,nr,cols=None):
    """one batch as xgf.load: rows of the classes 0..9 (inputs, class, sources, number of the reference row or -1) and the query rows of the four splits; only the inputs cols (order of cols)"""
    from scratch.donorlink.g8ok import keep
    from scratch.donorlink.zc2 import halves
    a=[np.load(f'scratch/donorlink/xc/{d}8a/{T}_{r}.npz',allow_pickle=True) for r in range(4)];g=np.concatenate([v['g'] for v in a]).astype(int);k=np.concatenate([v['k'] for v in a]);s=np.repeat(np.arange(4),[len(v['g']) for v in a]);n=len(g);O=[];o=0
    def part(x):
        nonlocal o
        w=x.shape[1]
        if cols is None:O.append(x.astype('f2',copy=False))
        else:q=np.flatnonzero((cols>=o)&(cols<o+w));O.append((q,x[:,cols[q]-o].astype('f2')))
        o+=w
    part(np.concatenate([v['V'][0].astype('f2') for v in a]));del a;h=LK/f'{d}_{T}.npy'
    if h.exists():part(np.load(h,mmap_mode='r'))
    else:assert not (Path('scratch/links/lk')/f'{T}.on').exists() and not any(LK.glob(f'z*_{T}.npy')),f'extra inputs missing: {h}'
    z=np.load(f'scratch/donorlink/ct/c9{d}/{T}.npz');assert (z['g']==g).all();part(z['tok'].reshape(n,-1));part(z['glo'])
    if cols is None:X=np.concatenate(O,1)
    else:
        X=np.empty((n,len(cols)),'f2')
        for q,x in O:X[:,q]=x
    del O;assert len(X)==n;P=np.load(f'scratch/donorlink/vs/par/{d}_{T}.npz');P=np.concatenate([P[f'p{r}'] for r in range(4)]);w=np.flatnonzero((g<99)&keep(d+'8a',T,g,k));h=np.full(n,-1)
    for r,v in enumerate(halves(T,nr,4+4*int(d[1:]))):q=np.flatnonzero((g==0)&(s==r));assert len(q)==len(v),(T,d,r,len(q),len(v));h[q]=v
    return X[w],g[w],P[w],h[w],[X[(g==99)&(s==r)] for r in range(4)]
def rank(X,Y,w,seed=1):
    """inputs in the order of their total gain in small trees with ten classes (50 rounds), classes of equal weight, class 0 three times"""
    import xgboost as xg
    import klcore as C
    w=w*(1/np.maximum(np.bincount(Y,w,minlength=10),1e-9))[Y]*np.where(Y==0,3,1);b=xg.train(dict(objective='multi:softprob',num_class=10,eta=.2,max_depth=0,max_leaves=15,grow_policy='lossguide',min_child_weight=20.,colsample_bytree=.3,subsample=.7,max_bin=64,tree_method='hist',device=C.dev,nthread=2,seed=seed),xg.QuantileDMatrix(X.astype('f4'),Y,weight=w/w.mean(),max_bin=64),50);im=np.zeros(X.shape[1])
    for a,v in b.get_score(importance_type='total_gain').items():im[int(a[1:])]=np.sum(v)
    return np.argsort(-im,kind='stable')
def run(T,Mo,TAG,SPEC,pred):
    import torch
    from src.data import TABLES,read_table
    from src.split import split
    import klcore as C
    out=pred/f'{T}.npz'
    if out.exists():return 'done before'
    t0=time.time();t=read_table(T);sp=split(t);q=np.asarray(sp.query);nref=len(sp.ref);n=len(q);y=np.asarray(t.y)[q];i=list(TABLES).index(T);o=int(sum(len(split(read_table(v)).query) for v in TABLES[:i]));PO=np.load(f"scratch/donorlink/post10_{os.environ.get('PFU','k2')}.npz")['PO'][o:o+n];ds=[d for d in SPEC.split(';') if Path(f'scratch/donorlink/xc/{d}8a/{T}_0.npz').exists()]
    if not ds:return 'no data'
    te=np.flatnonzero(y<=0);u0=np.where(y==0,1.,np.where(y<0,PO[:,0],0.));u0[u0<=.02]=0;fo=np.random.default_rng([SEED,int(T[1:]),79]).integers(0,FO,n);fo[te]=np.random.default_rng([SEED,int(T[1:]),77]).permutation(len(te))%FO   # labelled rows (in no context) are judged by the contexts of one random fold
    st=pred/'tmp';st.mkdir(exist_ok=True);D={};cols=None;R=[];nb=min(NB,len(ds))
    for b in range(B):
        f=st/f'{T}_{b}.npy'
        if f.exists():R.append(np.load(f));continue
        use=[ds[(nb*b+j+(b*nb)//len(ds))%len(ds)] for j in range(nb)] if len(ds)>nb else ds;use=list(dict.fromkeys(use))
        if cols is None:   # inputs and bins from the first four batches, the same after an interruption
            r=np.random.default_rng([5,SEED]);X,Y,W,A,O=[],[],[],[],[]
            for d in ds[:nb]:
                x,g,P,_,Q=load(d,T,nref);j=np.flatnonzero(g>0);j=np.sort(r.permutation(j)[:90000//nb]);z=np.flatnonzero(g==0);J=np.flatnonzero(u0>0);X+=[x[j],x[z]]+[v[J] for v in Q];Y+=[g[j],g[z]]+[np.zeros(len(J),int)]*4;W+=[np.ones(len(j)),np.ones(len(z))]+[.25*u0[J]]*4;O+=[P[j],np.full((len(z),2),-1)]+[np.stack([J,J],1)]*4;A.append(x[j]);del x,Q;gc.collect()
            A=np.concatenate(A);ed=C.edges(A[r.permutation(len(A))[:20000]]);del A;X=C.binned(np.concatenate(X),ed);Y,W,O=np.concatenate(Y),np.concatenate(W),np.concatenate(O);cols=[]
            for k in range(FO):m=~((O>=0)&(fo[np.maximum(O,0)]==k)).any(1);cols.append(rank(X[m],Y[m],W[m])[:NF])
            ne=X.shape[1];del X;al=np.unique(np.concatenate(cols));ck=[np.searchsorted(al,c) for c in cols];ed=[ed[c] for c in al];gc.collect();torch.cuda.empty_cache();print(' ',T,'inputs',ne,'used per fold',len(cols[0]),'in all folds together',len(al),'first ten',cols[0][:10].tolist(),f'{time.time()-t0:.0f}s',flush=True)
        for d in [d for d in D if d not in use]:del D[d]
        for d in use:
            if d in D:continue
            x,g,P,h,Q=load(d,T,nref,al);D[d]=(C.binned(x,ed),g,P,h,[C.binned(v,ed) for v in Q]);del x,Q;gc.collect()
        X=np.concatenate([D[d][0] for d in use]);Y=np.concatenate([D[d][1] for d in use]);P=np.concatenate([D[d][2] for d in use]);H=np.concatenate([D[d][3] for d in use]);nr=[len(np.unique(D[d][3][D[d][1]==0])) for d in use];J=np.flatnonzero(u0>0);XT=np.concatenate([v[J] for d in use for v in D[d][4]]);JT=np.tile(J,4*len(use));r=np.random.default_rng([13,SEED,b]);vs=[(d,s) for s in range(4) for d in use];vs=[vs[j] for j in sorted(r.permutation(len(vs))[:NV])];p=np.zeros((len(vs),n,10),'f4');cn=[]
        for k in range(FO):
            ok=~((P>=0)&(fo[np.maximum(P,0)]==k)).any(1);qi=np.flatnonzero(fo==k);c_=ck[k];XQ=np.concatenate([D[d][4][s][qi][:,c_] for d,s in vs]);z=0;G=[np.flatnonzero(ok&(Y==c)) for c in range(1,10)];ref=np.flatnonzero(Y==0);G=[(c+1,v) for c,v in enumerate(G) if len(v)]
            for c in range(CX):
                r=np.random.default_rng([7,SEED,b,c,k]);a=r.permutation(ref);a=a[np.unique(H[a],return_index=True)[1]];e=r.permutation(np.flatnonzero(fo[JT]!=k));e=e[np.unique(JT[e],return_index=True)[1]];e=e[r.random(len(e))<u0[JT[e]]];S=[r.choice(v,min(NC,len(v)),replace=False) for _,v in G];x=np.concatenate([X[a][:,c_],XT[e][:,c_]]+[X[v][:,c_] for v in S]);yy=np.r_[np.zeros(len(a)+len(e),int),np.repeat([v for v,_ in G],[len(v) for v in S])];w=r.permutation(len(yy));cl,yc=np.unique(yy[w],return_inverse=True);v=C.ask(Mo,x[w],yc.ravel(),XQ,100000*SEED+1000*b+10*c+k);m=np.bincount(yy,minlength=10)[cl];v=v/(m/m.mean());z=z+v/v.sum(1,keepdims=True);cn.append((len(a),len(e),int(m[1:].min())))
            pk=np.full((len(z),10),1e-7);pk[:,cl]=np.maximum(z/CX,1e-7);p[:,qi]=(pk/pk.sum(1,keepdims=True)).reshape(len(vs),len(qi),10)
        assert np.isfinite(p).all() and (p.sum(2)>.99).all();np.save(f,p);R.append(p);print(' ',T,'round',b,'batches',','.join(use),'reference rows per batch',nr,'different ones',len(np.unique(H[H>=0])),'context: reference, test rows, rows per generator',np.array(cn).mean(0).round().astype(int).tolist(),'views',len(vs),f'{time.time()-t0:.0f}s',flush=True)
    p=np.concatenate(R);np.savez_compressed(out,P=p.astype('f4'),rows=np.arange(n));[(st/f'{T}_{b}.npy').unlink(missing_ok=True) for b in range(B)];return f'rows {n} inputs {len(cols[0]) if cols is not None else 0} views {len(p)} {time.time()-t0:.0f}s'
if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).parent));import klcore as C
    TAG,SPEC,TB=sys.argv[1:4];pred=Path('scratch/donorlink/kl')/TAG;pred.mkdir(parents=True,exist_ok=True)
    try:from scratch.donorlink import savem as SM;SM.settings(TAG,data=SPEC,tables=TB,model=f'Kumo Tabular {SIZE}, detector with ten classes',weights=C.SHA[SIZE],package='structured-data-models 0.3.0',par=dict(NC=NC,CTXS=CX,ROUNDS=B,NB=NB,VIEWS=NV,NF=NF,FO=FO,SEED=SEED,LKDIR=str(LK),PFU=os.environ.get('PFU','k2')))
    except Exception as e:print('settings not written:',e)
    t0=time.time();Mo=C.model(SIZE);print(f'KD {TAG} size {SIZE} rows per generator {NC} contexts {CX} rounds {B} views {NV} inputs {NF} folds {FO} seed {SEED} batches {SPEC}',flush=True)
    for T in TB.split(','):print(T,run(T,Mo,TAG,SPEC,pred),f'total {time.time()-t0:.0f}s',flush=True)
    print('KLDETDONE')
