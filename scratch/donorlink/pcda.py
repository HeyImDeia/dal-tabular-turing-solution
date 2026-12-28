"""As pcd2.py with the enlarged reference of augctx.py; ok marks the scored rows. usage: pcda.py OUT reps tables.
Reference-based evidence per row and column, everything fitted on half A only. Row order of dens.py (q, B, h, g3, g6..g9).
Groups: r = log p(x_j|rest)-log p(x_j); w = normal score of the conditional quantile (sign and size of the misfit); s = as r but given the earlier columns only; n = nearest-neighbour distances and exact matches; b = fit of a column given its own block / the other block of the G2 cut (row sums and minima).
usage: pcd2.py OUT reps tables"""
import sys,time,os,warnings;warnings.filterwarnings('ignore');sys.path.insert(0,'.')
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import ndtri
from sklearn.ensemble import RandomForestRegressor as RR,RandomForestClassifier as RC
OUTD=Path('scratch/donorlink/dens');NB=int(os.environ.get('NB','32'));GR=os.environ.get('GR','rwsnb');NT=int(os.environ.get('NT','40'));LF=int(os.environ.get('LF','8'));MF=float(os.environ.get('MF','.4'));KD=os.environ.get('KD','rf')
def forest(X,Z,j,isc,bn,rk,g,nA,rng,NT,leaf,mf):
    """conditional bin distribution of column j for every row after nA: returns log ratio to the marginal and mid-quantile"""
    K=len(g)
    if KD=='et':from sklearn.ensemble import ExtraTreesRegressor as TR,ExtraTreesClassifier as TC
    else:TR,TC=RR,RC
    m=(TC if isc else TR)(NT,min_samples_leaf=leaf,max_features=mf,bootstrap=True,random_state=int(rng.integers(1<<30)),n_jobs=1).fit(X[:nA],bn[:nA] if isc else rk);p=np.zeros(len(X)-nA);c=np.zeros(len(X)-nA);bq=bn[nA:]
    for e in m.estimators_:
        L=e.apply(X[:nA]);W=e.apply(X[nA:]);u,inv=np.unique(L,return_inverse=True);H=np.zeros((len(u),K));np.add.at(H,(inv,bn[:nA]),1)
        if not isc and K>8:G=np.pad(H,((0,0),(1,1)),mode='edge');H=.25*G[:,:-2]+.5*H+.25*G[:,2:]
        H=(H+3*g)/(H.sum(1,keepdims=True)+3);k=np.searchsorted(u,W).clip(0,len(u)-1);h=H[k,bq];p+=h
        if not isc:C=np.cumsum(H,1);c+=C[k,bq]-.5*h
    return np.log(p/NT)-np.log(g[bq]),ndtri(np.clip(c/NT,.002,.998)) if not isc else np.zeros(len(c))
def fits(M,nA,isc,side,rng):
    from sklearn.neighbors import NearestNeighbors
    nQ=len(M)-nA;d=M.shape[1];E=[]
    for j in range(d):
        if isc[j]:E.append(np.eye(int(M[:,j].max())+1)[M[:,j].astype(int)])
        else:r=np.sort(M[:nA,j]);E.append((((np.searchsorted(r,M[:,j],'left')+np.searchsorted(r,M[:,j],'right'))/2)/nA)[:,None])
    own=np.concatenate([[j]*e.shape[1] for j,e in enumerate(E)]);Z=np.hstack(E).astype('f');R,Wq,S=(np.zeros((nQ,d),'f') for _ in range(3));B=np.zeros((nQ,4),'f');mn=np.zeros((nQ,2),'f')+9
    c=min(1.,nA/1000)
    for j in range(d):
        x=M[:,j]
        if isc[j]:K=int(x.max())+1;bn=x.astype(int)
        else:ed=np.unique(np.quantile(x[:nA],np.arange(1,NB)/NB));K=len(ed)+1;bn=np.searchsorted(ed,x,'right')
        g=np.bincount(bn[:nA],minlength=K)+.5;g=g/g.sum();rk=np.searchsorted(np.sort(x[:nA]),x[:nA])/nA
        if 'r' in GR or 'w' in GR:R[:,j],Wq[:,j]=forest(Z[:,own!=j],Z,j,isc[j],bn,rk,g,nA,rng,NT,LF,MF)
        if 's' in GR and j:S[:,j]=forest(Z[:,own<j],Z,j,isc[j],bn,rk,g,nA,rng,20,15,.7)[0]
        if 'b' in GR:
            for u,sel in enumerate((side==side[j],side!=side[j])):
                k=sel&(np.arange(d)!=j)
                if k.any():v=forest(Z[:,np.isin(own,np.flatnonzero(k))],Z,j,isc[j],bn,rk,g,nA,rng,16,12,.5)[0];B[:,u]+=v;mn[:,u]=np.minimum(mn[:,u],v)
    B[:,2:]=mn;N=np.zeros((nQ,0),'f')
    if 'n' in GR:
        w=np.array([.7 if isc[k] else 1. for k in own]);nn=NearestNeighbors(n_neighbors=20,metric='manhattan',algorithm='brute',n_jobs=1).fit(Z[:nA]*w);ds,ix=[],[]
        for u in range(nA,len(M),2000):a_,b_=nn.kneighbors(Z[u:u+2000]*w);ds.append(a_);ix.append(b_)
        ds,ix=np.vstack(ds),np.vstack(ix);eq=np.stack([(M[nA:]==M[ix[:,k]]) for k in range(20)],1).sum(2);N=np.column_stack([np.log(ds[:,0]+.01),np.log(ds[:,4]+.01),np.log(ds[:,19]+.01),np.log((ds[:,0]+.01)/(ds[:,19]+.01)),eq[:,0],eq.max(1),eq.mean(1)]).astype('f')
    return R,Wq,S,N,B
def one(a):
    n,rep,OUT=a;f=OUTD/OUT/f'{n}_{rep}.npz'
    if f.exists():return n,rep,0.
    t0=time.time();from scratch.donorlink.augctx import prep,inctx,FOLDS
    p=prep(n,rep);M,nA,sz,ok,fold=p['M'],p['nA'],p['sz'],p['ok'],p['fold'];rng=np.random.default_rng([rep,p['t'].index,17]);o=None
    for c in FOLDS:
        q=np.flatnonzero(ok&(fold==c));C=np.r_[np.arange(nA),p['E'][inctx(p['Ef'],c)]];v=fits(M[np.r_[C,q]],len(C),p['isc'],p['side'],rng)
        if o is None:o=[np.zeros((len(M),x.shape[1]),'f') for x in v]
        for x,y in zip(o,v):x[q]=y
    f.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,sz=sz[1:]-nA,ok=ok[nA:],**{k:x[nA:] for k,x in zip('rwsnb',o)});return n,rep,time.time()-t0
if __name__=='__main__':
    from src.data import TABLES,read_table
    OUT,reps,tb=sys.argv[1:4];TT=TABLES if tb=='all' else [n for n in TABLES if (read_table(n).y>0).any()] if tb=='lab' else tb.split(',');J=[(n,r,OUT) for r in range(int(reps)) for n in sorted(TT,key=lambda n:-read_table(n).x.size)]
    with ProcessPoolExecutor(int(os.environ.get('W','10'))) as ex:
        for n,r,s in ex.map(one,J,chunksize=1):print(n,r,f'{s:.0f}s',flush=True)
