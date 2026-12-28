"""Trees on the graphics card (XGBoost) with all inputs: evidence of the row (xc cache), extra inputs (LKDIR) and the inputs of the networks per column and per row (ct cache: tok, glo), which the LightGBM trees (gbt10.py) do not get. Same rows, classes, weights and folds as gbt10.py: classes have equal total weight; every test row joins class 0 with its probability of being real as weight (posterior PFU) and is predicted only by trees that did not see it nor simulated copies of it (FOLDS parts); hold-out reals join with weight 1. No labelled rows in training.
usage: xgf.py TAG "z235;z239;.." T,T ROUNDS ; env PFU LKDIR SEEDS=0 FOLDS=2 NL=15 NINE (1 = only the nine generators: attribution, P[0] = 0) UW (.25; factor on the weight of the test rows used as reals) LSW (0; > 0: a test row that was in the list of further real rows of a batch, so a source of its simulated copies, joins class 0 in each of the four splits of this batch with this weight instead of UW x P(real): .5 gives every real row the weight it has among the sources) TWW (1; weight of the rows of twin batches, number 500 and up, in relation to normal batches) LR CS SS L2 MCW MB TOK (1) RPT (600000; every tree sees at most that many rows) CWP (name of a composition post10_<CWP>.npz: a generator that is probably not in the table gets less weight in the training, its probability of being present, at least .02; the predictions are corrected back to equal weights) FREE (0; 1 = with NINE=1 a test row that was in no list of further real rows of the training batches, so never a source of simulated copies, is predicted by the trees of all folds) CONT (tag of a finished run with the same data and settings: its saved trees get further rounds up to ROUNDS, XGBoost seed + 5000)
Models: mdl/<TAG>/<T>_<seed>_<fold>.ubj, predictions scratch/g6hunt/pred/<TAG>/<T>.npz (P = views x rows x 10)"""
import sys,os,time,warnings;warnings.filterwarnings('ignore')
import numpy as np,xgboost as xg
from pathlib import Path
from src.data import TABLES,read_table
from src.split import split
from scratch.donorlink.g8ok import keep
from scratch.donorlink import savem as SM
TAG,SPEC,TB,NR=sys.argv[1:5];NR=int(NR);E=lambda k,v:type(v)(os.environ.get(k,v))
LR,NL,CS,SS,L2,MCW,MB,FO,NINE,UW,TOK,RPT,FREE=E('LR',.05),E('NL',15),E('CS',.2),E('SS',.7),E('L2',5.),E('MCW',20.),E('MB',63),E('FOLDS',2),E('NINE',0),E('UW',.25),E('TOK',1),E('RPT',600000.),E('FREE',0);LSW=E('LSW',0.);TWW=E('TWW',1.);CWP=os.environ.get('CWP','');CONT=os.environ.get('CONT','');CSD=E('CSD',5000);SEEDS=[int(v) for v in os.environ.get('SEEDS','0').split(',')];LK=Path(os.environ.get('LKDIR','scratch/links/lkx'));mb=MB+1
class It(xg.DataIter):
    """hands the rows to XGBoost in pieces, so that they stay in half precision in the main memory"""
    def __init__(s,x):s.x=x;s.i=0;super().__init__()
    def next(s,f):
        if s.i>=len(s.x):return 0
        f(data=s.x[s.i].astype('f4'));s.i+=1;return 1
    def reset(s):s.i=0
def load(d,T):
    """rows of one batch: inputs, class, parents ; inputs of the query rows per split"""
    f=Path(f'scratch/donorlink/xc/{d}8a/{T}_0.npz')
    if not f.exists():return None
    a=[np.load(f'scratch/donorlink/xc/{d}8a/{T}_{r}.npz',allow_pickle=True) for r in range(4)];g=np.concatenate([v['g'] for v in a]).astype(int);k=np.concatenate([v['k'] for v in a]);s=np.repeat(np.arange(4),[len(v['g']) for v in a]);L=[np.concatenate([v['V'][0] for v in a]).astype('f2')];h=LK/f'{d}_{T}.npy'
    if h.exists():L.append(np.load(h).astype('f2'))
    else:assert not (Path('scratch/links/lk')/f'{T}.on').exists() and not any(LK.glob(f'z*_{T}.npy')),f'extra inputs missing: {h}'
    if TOK:
        z=np.load(f'scratch/donorlink/ct/c9{d}/{T}.npz');assert (z['g']==g).all();L+=[z['tok'].reshape(len(g),-1),z['glo']]
    X=np.hstack(L);assert X.dtype==np.float16 and len(X)==len(g);P=np.load(f'scratch/donorlink/vs/par/{d}_{T}.npz');P=np.concatenate([P[f'p{r}'] for r in range(4)]);w=(g<99)&(g>=NINE)&keep(d+'8a',T,g,k);return X[w],g[w],P[w],[X[(g==99)&(s==r)] for r in range(4)]
def run(T):
    out=Path('scratch/g6hunt/pred')/TAG/f'{T}.npz'
    if out.exists():return 'done before'
    t0=time.time();D=[(d,load(d,T)) for d in SPEC.split(';')];DN=[d for d,v in D if v is not None];D=[v for _,v in D if v is not None]
    if not D:return 'no data'
    i=list(TABLES).index(T);o=int(sum(len(split(read_table(q)).query) for q in TABLES[:i]));y=np.asarray(read_table(T).y)[split(read_table(T)).query];n=len(y);PO=np.load(f"scratch/donorlink/post10_{os.environ['PFU']}.npz")['PO'][o:o+n];Q=[v for d in D for v in d[3]];assert all(len(v)==n for v in Q)
    te=np.flatnonzero(y<=0);u0=np.where(y==0,1.,PO[:,0]);J=np.flatnonzero((y<=0)&(u0>.02)) if not NINE else np.zeros(0,int);X=[d[0] for d in D]+([np.concatenate([v[J] for v in Q])] if len(J) else []);Y=np.concatenate([d[1] for d in D]+[np.zeros(len(J)*len(Q),int)]);A=np.concatenate([d[2] for d in D]);BW=np.concatenate([np.full(len(v[1]),TWW if int(d[1:])>=500 else 1.) for d,v in zip(DN,D)]);nf=X[0].shape[1];N0=len(A);del D
    pa=dict(objective='multi:softprob',num_class=10-NINE,eta=LR,max_depth=0,max_leaves=NL,grow_policy='lossguide',min_child_weight=MCW,colsample_bytree=CS,subsample=min(SS,RPT/len(Y)),reg_lambda=L2,max_bin=mb,tree_method='hist',device='cuda',nthread=2)
    WJ=np.concatenate([np.tile(np.where(np.isin(J,np.load(f'scratch/donorlink/aug{d}.npz')[T+'_e']),LSW,UW*u0[J]) if LSW else UW*u0[J],4) for d in DN]);assert len(WJ)==len(J)*len(Q)
    dm=xg.QuantileDMatrix(It(X),max_bin=mb);dm.set_label(Y-NINE);dq=xg.QuantileDMatrix(It(Q),ref=dm,max_bin=mb);del X;S=np.zeros((len(Q),n,10));W=np.zeros(n);cw=np.ones(10);free=np.zeros(n,bool);md=SM.D/TAG;md.mkdir(parents=True,exist_ok=True);t1=time.time()
    if CWP:cw[1:]=np.maximum(np.load(f'scratch/donorlink/post10_{CWP}.npz')['Q'][i][-9:],.02)
    if FREE and NINE:free[:]=True;free[np.unique(np.concatenate([np.load(f'scratch/donorlink/aug{d}.npz')[T+'_e'] for d in SPEC.split(';')]))]=False
    for sd in SEEDS:
        fo=np.full(n,-1);fo[te]=np.random.default_rng([sd,int(T[1:]),77]).permutation(len(te))%FO
        for k in range(FO):
            U=np.r_[(1.-((A>=0)&(fo[np.maximum(A,0)]==k)).any(1))*BW,WJ*np.tile(fo[J]!=k,len(Q))];w=(cw/np.bincount(Y,U,minlength=10))[NINE:][Y-NINE]*U;dm.set_weight(w/w.mean());b0=xg.Booster(model_file=str(SM.D/CONT/f'{T}_{sd}_{k}.ubj')) if CONT else None;b=xg.train({**pa,'seed':sd*10+k+(CSD if CONT else 0)},dm,NR-(b0.num_boosted_rounds() if CONT else 0),xgb_model=b0);b.save_model(md/f'{T}_{sd}_{k}.ubj');m=(fo==k)|(fo<0)|free;W+=m;p=np.log(b.predict(dq).reshape(len(Q),n,-1)+1e-7)-np.log(cw[NINE:]);p=np.concatenate([np.full((len(Q),n,1),-16.),p],2) if NINE else p;S[:,m]+=p[:,m]
    L=S/W[None,:,None];L-=np.logaddexp.reduce(L,2,keepdims=True);np.savez_compressed(out,P=np.exp(L).astype('f4'));return f'rows {N0} inputs {nf} views {len(Q)} {time.time()-t0:.0f}s (reading {t1-t0:.0f}s)'
if __name__=='__main__':
    (Path('scratch/g6hunt/pred')/TAG).mkdir(parents=True,exist_ok=True);SM.settings(TAG,data=SPEC,tables=TB,trees=NR,xgboost=xg.__version__,seeds=f'XGBoost seed = 10 x seed + fold, seeds {SEEDS}; test-row folds default_rng([seed, table number, 77])',par=dict(LR=LR,NL=NL,CS=CS,SS=SS,L2=L2,MCW=MCW,MB=MB,FOLDS=FO,NINE=NINE,UW=UW,TOK=TOK,RPT=RPT,LKDIR=str(LK),CWP=CWP,FREE=FREE,LSW=LSW,TWW=TWW,CONT=CONT,CSD=CSD if CONT else 0));t0=time.time()
    for T in TB.split(','):print(T,run(T),f'total {time.time()-t0:.0f}s',flush=True)
