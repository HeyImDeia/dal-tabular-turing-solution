"""Core of the last-stage models with Kumo Tabular (klatt.py attribution, kldet.py detector): an open in-context model reads finished inputs of simulated rows (context, with their class) and gives class probabilities for the query rows; nothing is trained.
Local contexts: the queries are grouped by k-means in the space of a linear discriminant analysis (8 directions); every group gets its own context = the M pool rows that are nearest to one of its queries (rank of the neighbour, smallest over the group). Left out: copies of the group's own rows (own) - a row never judges itself or its copies, so no folds are needed. At most V copies per source row and class of the copying generators (1, 2, 5): near a query lie many copies of the same visible rows, and the model would learn that copies have sisters nearby, which is wrong for copies of hidden rows. The choice of the context depends on the inputs only; the output is divided by the number of pool rows per class (equal weight per class).
Used by both the production scripts and the judge on simulated rows (same code). Package structured-data-models 0.3.0 and weights: scratch/kumo (get.sh), paths relative to the project folder; other places with the env variables KUMOPKG (folders, separated by ;) and WEIGHTS (<size>/classifier.pt). Both are checked by checksum / version."""
import os,sys,time,hashlib,numpy as np,torch
from pathlib import Path
sys.path[:0]=[p for p in os.environ.get('KUMOPKG','scratch/kumo/pkg;scratch/challenge/icldeps').split(';') if Path(p).exists()]
SHA=dict(small='1ff91f484e19021aaf7d9eff6cc07e6d95a60b4aaad473e83e2ab2c3bfd2b617',medium='70d6aee8fd13416300afead71a5145a40edb790952e2417d87f27b3f7e57793d',large='cc21484316949641cc3d65a7bb6c36cdea854cc569435755ff23b850018ec613')
dev=os.environ.get('DEV','cuda')   # cpu only for a small test of the script
def model(size):
    """classifier with the pinned weights, no access to the network"""
    import sdm
    from sdm import Task
    assert sdm.__version__=='0.3.0',sdm.__version__
    f=Path(os.environ.get('WEIGHTS','scratch/kumo/weights'))/size/'classifier.pt';h=hashlib.sha256(f.read_bytes()).hexdigest();assert h==SHA[size],(f,h);M=sdm.models.KumoTabular(task='classification',size=size,pretrained=False,device=dev);M.models[Task.classification].load_state_dict(torch.load(f,map_location=dev,weights_only=True));q=os.environ.get('FT')
    if q:h=hashlib.sha256(Path(q).read_bytes()).hexdigest();M.models[Task.classification].load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(q,map_location=dev,weights_only=True).items()});print('further-trained weights',q,h[:16],flush=True)
    return M.eval()
def probs(o,n):
    c=[int(x) for x in list(o.columns.values())[0]];p=o.numerical.float().cpu().numpy();z=np.zeros((len(p),n),'f4');z[:,c]=p;return z   # columns come in shuffled class order: read them by name
def ask(Mo,xc,yc,xq,seed,step=6000):
    """probabilities of the classes present in yc (0..n-1) for the rows xq"""
    n=int(yc.max())+1;xc=torch.tensor(xc.astype('f4'),device=dev);yt=torch.tensor(yc,device=dev)[:,None];z=[]
    with torch.no_grad(),torch.amp.autocast(dev,dtype=torch.float16 if dev=='cuda' else torch.bfloat16):
        for a in range(0,len(xq),step):z.append(probs(Mo(xc,yt,torch.tensor(xq[a:a+step].astype('f4'),device=dev),num_estimators=1,generator=torch.Generator(dev).manual_seed(seed)),n))
    return np.concatenate(z)
def edges(X):
    """63 quantile bins per input from a sample of simulated rows"""
    return [np.unique(np.quantile(v[np.isfinite(v)].astype('f4'),np.arange(1,63)/63)) if np.isfinite(v).any() else np.zeros(1,'f4') for v in X.T]
def binned(X,E):
    C=np.empty(X.shape,'u1')
    for j,e in enumerate(E):v=X[:,j].astype('f4');b=np.searchsorted(e,v,'right').astype('u1');b[~np.isfinite(v)]=255;C[:,j]=b
    return C
def rank(X,Y,nc):
    """inputs in the order of their total gain in small trees (50 rounds, 90,000 rows)"""
    import xgboost as xg
    s=np.random.default_rng(1).permutation(len(Y))[:90000];b=xg.train(dict(objective='multi:softprob',num_class=nc,eta=.2,max_depth=0,max_leaves=15,grow_policy='lossguide',min_child_weight=20.,colsample_bytree=.3,subsample=.7,max_bin=64,tree_method='hist',device=dev,nthread=2),xg.QuantileDMatrix(X[s].astype('f4'),Y[s],max_bin=64),50);im=np.zeros(X.shape[1])
    for a,v in b.get_score(importance_type='total_gain').items():im[int(a[1:])]=np.sum(v)
    return np.argsort(-im,kind='stable')
def fl(A):x=torch.tensor(A.astype('f4'),device=dev);return torch.where(x==255,torch.full_like(x,127.),x)/64-2
def lda(A,y,cl,sh=.05):
    """directions in which the classes differ, within-class spread = 1"""
    d=A.shape[1];mu=torch.stack([A[y==g].mean(0) for g in cl]);Sw=sum((lambda c:c.T@c/len(c))(A[y==g]-mu[i]) for i,g in enumerate(cl))/len(cl);Sw=(1-sh)*Sw+sh*torch.eye(d,device=dev)*Sw.diagonal().mean();l,U=torch.linalg.eigh(Sw.double());H=U@torch.diag(l.clamp_min(1e-6)**-.5)@U.T;B=(mu-mu.mean(0)).double()@H;_,s,V=torch.linalg.svd(B,full_matrices=False);return (H@V[:min(8,len(cl)-1)].T).float()
def kmeans(A,K,r,it=25):
    """on the processor in double precision, so that a run can be repeated exactly"""
    A=A.astype('f8');C=A[r.choice(len(A),K,replace=False)].copy();a2=(A**2).sum(1)[:,None];near=lambda C:(a2-2*A@C.T+(C**2).sum(1)).argmin(1)
    for _ in range(it):
        a=near(C);n=np.bincount(a,minlength=K)
        for k in np.flatnonzero(n):C[k]=A[a==k].mean(0)
    return near(C)
def thin(y,P,V,nref,r):
    """at most V copies per source row and class; copies of visible reals carry no name (-2): V x their number rows. Returns the rows kept"""
    kp=np.ones(len(y),bool)
    for g in(1,2,5):
        j=r.permutation(np.flatnonzero(y==g))
        if not len(j):continue
        a=P[j,0];kp[j]=False;e=j[a>=0];s=a[a>=0];o=np.argsort(s,kind='stable');s=s[o];rk=np.arange(len(s))-np.searchsorted(s,s,'left');kp[e[o][rk<V]]=True;kp[j[a<0][:V*nref]]=True
    return np.flatnonzero(kp)
def local(Mo,X,y,P,XQ,own,nq,nref,seed,K=32,M=12000,V=4,NN=600,log=None):
    """X y P: pool rows (binned inputs, class 1..9, sources), XQ: query rows, own: rows x 2 positions in the query list that a query stands for (test row: itself; simulated row: its sources), nq: length of the query list. Returns probabilities (queries x 9, absent classes 0)"""
    r=np.random.default_rng([3,seed]);i=thin(y,P,V,nref,r);X,y,P=X[i],y[i],P[i];CL=np.unique(y);NT=np.bincount(y,minlength=10)[1:];A=fl(X);s=np.concatenate([r.choice(np.flatnonzero(y==g),min(6000,int(NT[g-1])),replace=False) for g in CL]);W=lda(A[torch.tensor(s,device=dev)],torch.tensor(y[s],device=dev),CL.tolist());PZ=A@W;del A;QZ=fl(XQ)@W;nn=min(NN,len(y));I=torch.cat([torch.cdist(q,PZ).topk(nn,1,largest=False).indices.cpu() for q in QZ.split(400)]).numpy();km=kmeans(QZ.cpu().numpy(),K,np.random.default_rng([7,seed]));del PZ,QZ;torch.cuda.empty_cache();out=np.zeros((len(XQ),9),'f4');mk=np.zeros(nq+1,bool);sz=[]
    for k in range(K):
        u=np.flatnonzero(km==k)
        if not len(u):continue
        mk[:]=False;o=own[u];mk[o[o>=0]]=True;bad=((P>=0)&mk[np.maximum(P,0)]).any(1);N=np.bincount(y[~bad],minlength=10)[1:].astype(float);j=I[u].T.ravel();j=j[~bad[j]];w,i=np.unique(j,return_index=True);ci=w[np.argsort(i)][:M];np.random.default_rng([11,seed,k]).shuffle(ci);yc=y[ci]-1;cl=np.unique(yc);z=np.ones((len(u),1),'f4') if len(cl)==1 else ask(Mo,X[ci],np.searchsorted(cl,yc),XQ[u],1000*seed+k);q=np.zeros((len(u),9));q[:,CL-1]=.3/len(ci);q[:,cl]=np.maximum(z,.3/len(ci));q[:,CL-1]/=N[CL-1]/N[CL-1].mean();out[u]=q/q.sum(1,keepdims=True);sz.append((len(u),len(ci),int(bad.sum())))
    if log is not None:z=np.array(sz);log.append(f"pool per class {NT.tolist()} groups {len(z)} queries per group {np.percentile(z[:,0],[0,50,100]).astype(int).tolist()} context rows {np.percentile(z[:,1],[0,50,100]).astype(int).tolist()} copies left out per group {int(z[:,2].mean())}")
    return out
