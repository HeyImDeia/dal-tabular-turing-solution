"""As icd.py with the enlarged reference of augctx.py (two folds of confidently real test rows). Modes full/own/oth in one run: folders <OUT>f, <OUT>o, <OUT>x; r and w are 0 and ok is False for rows that are not scored. usage: icda.py OUT reps tables [shard/n]; env NEF NEO NEX.
Per-column conditional fit with an in-context model instead of forests: TabICL v2 regressor (numeric columns, normal scores) or classifier (columns with at most 10 levels), context = half A only. Same outputs r and w and same row order as pcd2.py.
usage: icd.py OUT reps tables [shard/n] ; env NE (ensemble members), MAF (share of half A used as context)"""
import sys,time,os,warnings;warnings.filterwarnings('ignore');sys.path.insert(0,'.');sys.path.insert(0,'scratch/challenge/icldeps');os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.special import ndtri
from tabicl import TabICLRegressor,TabICLClassifier
from src.data import TABLES,read_table
from src.split import split
from scratch.donorlink.pools import frame
from scratch.donorlink.augctx import prep,inctx,FOLDS
OUTD=Path('scratch/donorlink/dens');NB=32;NE=int(os.environ.get('NE','2'));MA=int(os.environ.get('MA','4000'));MAF=float(os.environ.get('MAF','1'));CK='scratch/challenge/tabicl-%s-v2-20260212.ckpt'
MODE=os.environ.get('MODE','full')  # columns used to predict column j: full = all others, seq = earlier, rev = later, own / oth = same / other block of the G2 cut
AL=np.r_[.002,.005,.01,np.arange(.02,.99,.02),.99,.995,.998]
class Keep:
    def _load_model(self):
        if not hasattr(self,'model_'):super()._load_model()
class Reg(Keep,TabICLRegressor):pass
class Clf(Keep,TabICLClassifier):pass

def fits(M,nA,isc,side,MODE,reg,clf):
    """M = context rows (first nA) followed by the rows to score"""
    nQ=len(M)-nA;d=M.shape[1];U=np.zeros_like(M);ctx=np.arange(nA) if nA<=MA else np.sort(np.random.default_rng(3).permutation(nA)[:MA]);R,W=np.zeros((nQ,d),'f'),np.zeros((nQ,d),'f')
    for j in range(d):
        if isc[j]:U[:,j]=M[:,j]
        else:r=np.sort(M[:nA,j]);U[:,j]=ndtri(np.clip(((np.searchsorted(r,M[:,j],'left')+np.searchsorted(r,M[:,j],'right'))/2+.0)/nA,.4/nA,1-.4/nA))
    for j in range(d):
        x=M[:,j];o=[k for k in range(d) if k!=j and (MODE=='full' or (MODE=='seq' and k<j) or (MODE=='rev' and k>j) or (MODE=='own' and side[k]==side[j]) or (MODE=='oth' and side[k]!=side[j]))];lv=np.unique(x[:nA])
        if not o:continue
        X=pd.DataFrame(U[:,o])
        for q,k in enumerate(o):
            if isc[k]:X[q]=X[q].astype(int).astype(str).astype('category')
        if isc[j] or len(lv)<=10:
            y=np.searchsorted(lv,x).clip(0,len(lv)-1) if not isc[j] else None
            if isc[j]:y=np.searchsorted(lv,x).clip(0,len(lv)-1);bad=~np.isin(x,lv)
            else:bad=np.zeros(len(x),bool)
            if len(lv)<2:continue
            g=np.bincount(y[:nA],minlength=len(lv))+.5;g=g/g.sum();clf.fit(X.iloc[ctx],y[ctx]);p=clf.predict_proba(X.iloc[nA:]);K=np.zeros((nQ,len(lv)));K[:,clf.classes_.astype(int)]=p;K=(K*nA+3*g)/(nA+3);b=y[nA:];R[:,j]=np.log(K[np.arange(nQ),b])-np.log(g[b]);R[bad[nA:],j]=-3
            if not isc[j]:C=np.cumsum(K,1);W[:,j]=ndtri(np.clip(C[np.arange(nQ),b]-.5*K[np.arange(nQ),b],.002,.998))
        else:
            ed=np.unique(np.quantile(x[:nA],np.arange(1,NB)/NB));bn=np.searchsorted(ed,x,'right');Kb=len(ed)+1;g=np.bincount(bn[:nA],minlength=Kb)+.5;g=g/g.sum();reg.fit(X.iloc[ctx],U[ctx,j]);Qn=reg.predict(X.iloc[nA:],output_type='quantiles',alphas=list(AL));Qn=np.sort(Qn,1)
            # edges between neighbouring bins on the normal-score scale
            su=np.sort(U[:nA,j]);e=np.array([(su[max(np.searchsorted(np.sort(x[:nA]),v,'left')-1,0)]+su[min(np.searchsorted(np.sort(x[:nA]),v,'left'),nA-1)])/2 for v in ed])
            C=np.zeros((nQ,Kb+1));C[:,-1]=1
            for m,v in enumerate(e):
                k=(Qn<=v).sum(1);lo=np.clip(k-1,0,len(AL)-1);hi_=np.clip(k,0,len(AL)-1);a,b=Qn[np.arange(nQ),lo],Qn[np.arange(nQ),hi_];w=np.where(b>a,(v-a)/np.maximum(b-a,1e-9),.5).clip(0,1);C[:,m+1]=np.where(k==0,AL[0]*.5,np.where(k==len(AL),1-(1-AL[-1])*.5,AL[lo]+w*(AL[hi_]-AL[lo])))
            K=np.maximum(np.diff(C,axis=1),0);K=(K*nA+3*g)/(K.sum(1,keepdims=True)*nA+3);b=bn[nA:];R[:,j]=np.log(K[np.arange(nQ),b])-np.log(g[b]);u=U[nA:,j];k=(Qn<=u[:,None]).sum(1);lo=np.clip(k-1,0,len(AL)-1);hi_=np.clip(k,0,len(AL)-1);a,c=Qn[np.arange(nQ),lo],Qn[np.arange(nQ),hi_];w=np.where(c>a,(u-a)/np.maximum(c-a,1e-9),.5).clip(0,1);W[:,j]=ndtri(np.clip(np.where(k==0,.001,np.where(k==len(AL),.999,AL[lo]+w*(AL[hi_]-AL[lo]))),.002,.998))
    return R,W
def one(n,rep,OUT,ms):
    todo=[m for m in ms if not (OUTD/(OUT+m[0])/f'{n}_{rep}.npz').exists()]
    if not todo:return
    t0=time.time();p=prep(n,rep);M,nA,sz,ok,fold=p['M'],p['nA'],p['sz'],p['ok'],p['fold']
    for key,mode,reg,clf in todo:
        R,W=np.zeros((len(M),M.shape[1]),'f'),np.zeros((len(M),M.shape[1]),'f')
        for c in FOLDS:
            q=np.flatnonzero(ok&(fold==c));C=np.r_[np.arange(nA),p['E'][inctx(p['Ef'],c)]];assert not np.isin(q,C).any();R[q],W[q]=fits(M[np.r_[C,q]],len(C),p['isc'],p['side'],mode,reg,clf)
        f=OUTD/(OUT+key)/f'{n}_{rep}.npz';f.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,sz=sz[1:]-nA,r=R[nA:],w=W[nA:],ok=ok[nA:])
    print(n,rep,'columns',M.shape[1],'context',nA,'+',len(p['E'])//2,'rows',int(ok.sum()),f'{time.time()-t0:.0f}s {torch.cuda.max_memory_allocated()/1e9:.1f}GB',flush=True)
if __name__=='__main__':
    OUT,reps,tb=sys.argv[1:4];TT=list(TABLES) if tb=='all' else tb.split(',');i0,k=map(int,(sys.argv[4] if len(sys.argv)>4 else '0/1').split('/'));kw=dict(allow_auto_download=False,device='cuda',batch_size=1,random_state=0,n_jobs=1,norm_methods=['none'],use_amp=True);ms=[]
    for key,mode,ne in(('f','full',os.environ.get('NEF','2')),('o','own',os.environ.get('NEO','1')),('x','oth',os.environ.get('NEX','1'))):
        if int(ne):ms.append((key,mode,Reg(model_path=CK%'regressor',kv_cache=False,n_estimators=int(ne),**kw),Clf(model_path=CK%'classifier',kv_cache=False,n_estimators=int(ne),**kw)))
    J=[(n,r) for r in range(int(reps)) for n in sorted(TT,key=lambda n:-read_table(n).x.size)]
    if os.environ.get('REV'):J=J[::-1]
    for n,r in J[i0::k]:one(n,r,OUT,ms)
