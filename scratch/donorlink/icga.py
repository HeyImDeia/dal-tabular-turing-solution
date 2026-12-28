"""Per-column conditional log densities under reals AND under every simulated generator: TabICL v2 with rows of one source as context, enlarged reference (augctx.prep). Copying generators and reals: context made from half A + the context fold of confidently real test rows, so no record of a scored row is in its context.
Numeric columns: mass of a window of +-H rank share around the value (or of its tie interval) relative to the marginal, from the predicted quantiles; categories and columns with at most 10 values: class probabilities. All log ratios to the marginal.
Output dens/OUT/<T>_<r>.npz: sz, ok, gs (0 = reals), PC (rows x sources x columns, float16). usage: icga.py OUT reps(comma) tables|all [shard/n]; env GS=0,1,4 MC NEG H"""
import sys,time,os,warnings;warnings.filterwarnings('ignore');sys.path.insert(0,'.');sys.path.insert(0,'scratch/challenge/icldeps');os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.special import ndtri
from tabicl import TabICLRegressor,TabICLClassifier
from src.data import TABLES,read_table
from src.split import split
from scratch.donorlink.pools import frame
from scratch.donorlink.half2 import halves_of,ncard
from scratch.donorlink.smv import hs
OUTD=Path('scratch/donorlink/dens');GS=[int(v) for v in os.environ.get('GS','0,1,4').split(',')];MC=int(os.environ.get('MC','3000'));NEG=int(os.environ.get('NEG','1'));HW=float(os.environ.get('H','.0125'));CK='scratch/challenge/tabicl-%s-v2-20260212.ckpt';HD=Path('scratch/donorlink/sim')/os.environ.get('HALFDIR','half6');SEL=os.environ.get('AUG','aug1')
AL=np.r_[.002,.005,.01,np.arange(.02,.99,.02),.99,.995,.998]
class Keep:
    def _load_model(self):
        if not hasattr(self,'model_'):super()._load_model()
class Reg(Keep,TabICLRegressor):pass
class Clf(Keep,TabICLClassifier):pass
def g5ctx(t,H,ref_idx,cols,NR,seed):
    """half6.g5rows for a given record sample"""
    from sklearn.neighbors import NearestNeighbors
    from scratch.donorlink.smv import design,encode
    from scratch.donorlink.evx3 import grids3,fine
    from scratch.donorlink.half6 import CF
    k=max(3,round(5*min(1.,len(H)/hs(t))));num,cat=list(t.num),list(t.cat);G=grids3(t,ref_idx);o=[];z,co=encode(H,num)
    for i,(rule,w) in enumerate(CF):
        r=np.random.default_rng([seed,t.index,i]);X=np.hstack([design(z,num,[])]+[pd.get_dummies(H[c]).to_numpy(float)*w for c in cat]) if num else np.hstack([pd.get_dummies(H[c]).to_numpy(float) for c in cat]);a=r.integers(len(z),size=NR);ix=NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X[a],return_distance=False);ix=np.where(ix==a[:,None],-1,ix);nb=np.array([[q for q in row if q>=0][:k] for row in ix]);b=nb[np.arange(NR),r.integers(0,k,NR)];u=r.random(NR);d={}
        for c in num:
            x=z[c].to_numpy(float);v=x[a]+u*(x[b]-x[a]);cont=c in G and G[c][2]
            if c in co:v=(np.rint(v) if not cont else v)*co[c][0]+co[c][1]
            if cont:v=np.where(x[a]==x[b],np.round(v,6),fine(G[c][0],G[c][5],v))
            d[c]=np.round(v,6)
        for c in cat:
            q=pd.factorize(H[c].astype(str),sort=True);L=np.asarray(q[1],object)
            if rule=='pick':d[c]=L[np.where(r.random(NR)<.5,q[0][a],q[0][b])]
            else:C=np.zeros((NR,len(L)));np.add.at(C,(np.repeat(np.arange(NR),k),q[0][nb].ravel()),1);d[c]=L[(C+r.random(C.shape)*.5).argmax(1)]
        o.append(pd.DataFrame(d)[cols])
    return pd.concat(o,ignore_index=True)
def context(t,g,H,ref_idx,hi,side,n,seed):
    """n simulated rows of a copying generator from the records H (original values)"""
    from scratch.donorlink.mixgen import mix
    from scratch.donorlink.seq3 import gen
    from scratch.donorlink.half4 import CF as C1
    cols=list(H.columns);num=list(t.num);r=np.random.default_rng([seed,t.index,g])
    if g==0:return H
    if os.environ.get('VL') and g in(4,5):
        from scratch.donorlink.vlev import sizes,apply as vapply,merge as vmerge
        H=H.copy()
        for c in t.cat:H[c]=vapply(H[c],sizes(H[c]),r)
        os.environ['VL']='';
        try:x=context(t,g,H,ref_idx,hi,side,n,seed)
        finally:os.environ['VL']='1'
        for c in t.cat:x[c]=vmerge(x[c])
        return x
    if g==1:return pd.concat([mix(H,num,c,n//3,[seed,t.index,i])[cols] for i,c in enumerate(C1)],ignore_index=True)
    if g==2:i,j=r.integers(0,len(H),(2,n));u,w=H.iloc[i].reset_index(drop=True),H.iloc[j].reset_index(drop=True);return pd.DataFrame({c:(u if side[q] else w)[c] for q,c in enumerate(cols)})
    if g==4:
        o=[];nf=6;m=min(len(H),hs(t))
        for k in range(nf):
            S=H.iloc[np.sort(r.choice(len(H),m,replace=False))].reset_index(drop=True);X=S.copy();lv={}
            for q in hi:lv[q]=np.array(sorted(S[q].unique()),object);X[q]=np.searchsorted(lv[q].astype(str),S[q].astype(str)).astype(float)
            x=gen(X,num+hi,f'l={max(3,round((30,25,20)[k%3]*min(1.,m/hs(t))))};o=rnd;enc=oh',n//nf,int(r.integers(1<<30)))
            for q in hi:x[q]=lv[q][x[q].to_numpy(int)]
            o.append(x[cols])
        return pd.concat(o,ignore_index=True)
    if g==5:return g5ctx(t,H,ref_idx,cols,n//3,seed)
def score(UC,MCx,UQ,MQ,isc,sortR,reg,clf):
    """log ratios of the query rows, one column at a time. UC/UQ normal scores or codes of context and query, MCx/MQ raw values; sortR = sorted reference values per column (marginal)"""
    nQ,d=MQ.shape;O=np.zeros((nQ,d),'f');m=len(UC)
    for j in range(d):
        s=sortR[j];lv=np.unique(s);nR=len(s)
        if len(lv)<2:continue
        o=[k for k in range(d) if k!=j];X=pd.DataFrame(np.vstack([UC[:,o],UQ[:,o]]))
        for q,k in enumerate(o):
            if isc[k]:X[q]=X[q].astype(int).astype(str).astype('category')
        if isc[j] or len(lv)<=10:
            f=lambda x:np.searchsorted(lv,x).clip(0,len(lv)-1) if isc[j] else np.abs(x[:,None]-lv[None]).argmin(1);y,yq=f(MCx[:,j]),f(MQ[:,j]);g0=np.bincount(f(s),minlength=len(lv))+.5;g0=g0/g0.sum();p=np.zeros((nQ,len(lv)))
            if len(np.unique(y))<2:p[:,y[0]]=1
            else:clf.fit(X.iloc[:m],y);p[:,clf.classes_.astype(int)]=clf.predict_proba(X.iloc[m:])
            K=(p*m+3*g0)/(m+3);O[:,j]=np.log(K[np.arange(nQ),yq])-np.log(g0[yq])
            if isc[j]:O[~np.isin(MQ[:,j],lv),j]=0
        else:
            a,b=np.searchsorted(s,MQ[:,j],'left')/nR,np.searchsorted(s,MQ[:,j],'right')/nR;c=(a+b)/2;w=np.maximum(b-a,2*HW);lo=np.clip(c-w/2,0,1-w);hi_=lo+w;reg.fit(X.iloc[:m],UC[:,j]);Q=np.sort(reg.predict(X.iloc[m:],output_type='quantiles',alphas=list(AL)),1);r_=np.arange(nQ)
            def F(z):
                k=(Q<=z[:,None]).sum(1);l=np.clip(k-1,0,len(AL)-1);h=np.clip(k,0,len(AL)-1);q0,q1=Q[r_,l],Q[r_,h];v=np.where(q1>q0,(z-q0)/np.maximum(q1-q0,1e-9),.5).clip(0,1);return np.where(k==0,AL[0]*np.exp(np.clip(z-Q[:,0],-8,0)*3),np.where(k==len(AL),1-(1-AL[-1])*np.exp(-np.clip(z-Q[:,-1],0,8)*3),AL[l]+v*(AL[h]-AL[l])))
            z0=np.where(lo<=.2/nR,-9,ndtri(np.clip(lo,1e-6,1-1e-6)));z1=np.where(hi_>=1-.2/nR,9,ndtri(np.clip(hi_,1e-6,1-1e-6)));P=np.maximum(F(z1)-F(z0),0);O[:,j]=np.log((P*m+3*w)/(m+3))-np.log(w)
    return O
def table(n,rep):
    t=read_table(n);s=split(t);cols=list(t.x.columns);num=list(t.num);sr=np.sort(s.ref);ref=t.x.iloc[sr][cols].reset_index(drop=True);ia,ib=halves_of(n,rep,len(ref));h=pd.read_parquet(HD/f'{n}_{rep}.parquet');P=[ref.iloc[ia],t.x.iloc[s.query][cols],ref.iloc[ib],h[cols]]+[frame(n,g,cols,ref,num,rep=rep)[cols] for g in(3,6,7,8,9)];sz=np.cumsum([0]+[len(x) for x in P]);D=pd.concat(P,ignore_index=True);hi=[c for c in t.cat if ncard(ref[c])>10];isc=np.array([c in t.cat and c not in hi for c in cols]);nA=len(ia)
    cut=__import__('scratch.donorlink.cuts',fromlist=['load']).load(n)[:len(cols)]>0;Oc=list(t.num)+list(t.cat);side=np.array([cut[Oc.index(c)] for c in cols]);a=np.load(f'scratch/donorlink/{SEL}.npz');E=nA+a[n+'_e'];Ef=a[n+'_f'];rg=np.random.default_rng([rep,t.index,41]);fold=rg.integers(0,2,len(D));fold[E]=1-Ef;ok=np.ones(len(D),bool);ok[:nA]=False
    from scratch.donorlink.worlds import is_z,zfold
    if is_z():
        fold[sz[3]:sz[4]]=h['__c'].to_numpy()
        for i,g in enumerate((3,6,7,8,9)):fold[sz[4+i]:sz[5+i]]=zfold(n,g,rep)
    else:
        for i in range(4,9):ix=np.arange(sz[i],sz[i+1]);ok[ix]=(np.arange(len(ix))%2)==rep%2
        if os.environ.get('POOLALL'):ok[sz[4]:]=True
    if os.environ.get('ONLYG'):  # score only the pool rows of these generators
        w=np.zeros(len(ok),bool)
        for g in os.environ['ONLYG'].split(','):i=4+(3,6,7,8,9).index(int(g));w[sz[i]:sz[i+1]]=True
        ok&=w
    from scratch.donorlink.augctx import fullq;ok,fold=fullq(ok,fold,sz,E,Ef)
    lev={c:np.unique(D[c].astype(str)) for c in cols if c not in num};enc=lambda F:np.column_stack([F[c].to_numpy(float) if c in num else np.searchsorted(lev[c],F[c].astype(str)).astype(float) for c in cols]);return dict(t=t,D=D,M=enc(D),enc=enc,nA=nA,sz=sz,isc=isc,hi=hi,side=side,ok=ok,fold=fold,E=E,Ef=Ef,sr=sr,cols=cols)
def one(n,rep,OUT,reg,clf):
    f=OUTD/OUT/f'{n}_{rep}.npz'
    if f.exists():return
    t0=time.time();p=table(n,rep);M,isc=p['M'],p['isc'];d=M.shape[1];R=np.zeros((len(M),len(GS),d),'f')
    from scratch.donorlink.augctx import inctx,FOLDS
    for c in FOLDS:
        q=np.flatnonzero(p['ok']&(p['fold']==c));C=np.r_[np.arange(p['nA']),p['E'][inctx(p['Ef'],c)]];assert not np.isin(q,C).any();H=p['D'].iloc[C].reset_index(drop=True);S=[np.sort(M[C,j]) for j in range(d)]
        def U(X):return np.column_stack([X[:,j] if isc[j] else ndtri(np.clip((np.searchsorted(S[j],X[:,j],'left')+np.searchsorted(S[j],X[:,j],'right'))/2/len(C),.4/len(C),1-.4/len(C))) for j in range(d)])
        UQ=U(M[q])
        for z,g in enumerate(GS):
            X=p['enc'](context(p['t'],g,H,p['sr'],p['hi'],p['side'],MC,100*rep+c));X=X if len(X)<=4000 else X[np.sort(np.random.default_rng(3).permutation(len(X))[:4000])];R[q,z]=score(U(X),X,UQ,M[q],isc,S,reg,clf)
    f.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,sz=p['sz'][1:]-p['nA'],ok=p['ok'][p['nA']:],gs=np.array(GS),PC=R[p['nA']:].astype('f2'));print(n,rep,'columns',d,'reference',len(C),'rows',int(p['ok'].sum()),f'{time.time()-t0:.0f}s {torch.cuda.max_memory_allocated()/1e9:.1f}GB',flush=True)
if __name__=='__main__':
    OUT,reps,tb=sys.argv[1:4];TT=list(TABLES) if tb=='all' else tb.split(',');i0,k=map(int,(sys.argv[4] if len(sys.argv)>4 else '0/1').split('/'));kw=dict(allow_auto_download=False,device='cuda',batch_size=1,random_state=0,n_jobs=1,norm_methods=['none'],use_amp=True,n_estimators=NEG,kv_cache=False);reg,clf=Reg(model_path=CK%'regressor',**kw),Clf(model_path=CK%'classifier',**kw)
    J=[(n,int(r)) for r in reps.split(',') for n in sorted(TT,key=lambda n:-read_table(n).x.size)]
    for n,r in J[i0::k]:one(n,r,OUT,reg,clf)
