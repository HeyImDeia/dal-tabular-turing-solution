"""matched9 plus exact TVAE (tvdens.py, folder TV) and TabularARGN (argn_dens.py, folder AR) log densities as input columns.
Matched TabICLv2 classifier with exact-value evidence. For each half split ref = A + B: copying generators and the real class come from B, exact-value counts are taken against A for every row (context and query),
so 'this value never occurs among visible reals' means the same thing in simulation and in the test set. Smooth generators come from pools.py.
usage: matched7.py TAG shard/n m reps ; env EXTRA=0 raw columns only, 1 adds per-column counts + summed log-likelihood ratios, 2 only the sums; LAB=1 labelled tables; TABS=.."""
import sys;from scratch.g6hunt.matched import *
from scratch.donorlink.pools import frame
from scratch.donorlink.half2 import halves_of,OUT as HALF
EDG=np.array([0,1,2,4,8,16,1e9]);K=6;NB=4
def cnt(v,u,k):
    v=np.round(np.asarray(v,float),6);j=np.searchsorted(u,v).clip(0,len(u)-1);return np.where(u[j]==v,k[j],0)
def ends(x,num):
    """cells sitting at the minimum or maximum of their own simulator fit"""
    v=x[num].to_numpy(float);M=np.zeros(v.shape,bool)
    for q in x['__k'].unique():
        i=np.flatnonzero(x['__k'].to_numpy()==q);w=v[i];M[i]=(w==w.min(0))|(w==w.max(0))
    return M
class Atoms:
    """count classes against A; class-conditional tables from the context rows"""
    def __init__(s,A,num):
        s.num=num;s.U=[np.unique(np.round(A[c].to_numpy(float),6),return_counts=True) for c in num];s.cut=[np.unique(np.quantile(A[c].to_numpy(float),np.arange(1,NB)/NB)) for c in num]
    def raw(s,x,M=None):
        C=np.stack([cnt(x[c],*s.U[i]) for i,c in enumerate(s.num)],1)
        if M is not None:C=np.where(M&(C<=3),0,C)
        return C,np.stack([np.searchsorted(s.cut[i],x[c].to_numpy(float)) for i,c in enumerate(s.num)],1)
    def fit(s,R):
        """R: dict class -> (C,pos)"""
        s.T=np.zeros((10,len(s.num),NB,K));cl={g:np.searchsorted(EDG,c,side='right')-1 for g,(c,_) in R.items()}
        for i in range(len(s.num)):
            H=np.stack([np.bincount(R[g][1][:,i]*K+cl[g][:,i],minlength=NB*K).reshape(NB,K) for g in range(10)]).astype(float);H[[0,1,2,4]]=H[[0,1,2,4]].sum(0)
            a=H.sum(1);pr=(a[0]+.5)/(a[0].sum()+.5*K);a=(a+4*pr)/(a.sum(1,keepdims=True)+4);s.T[:,i]=np.log((H+10*a[:,None])/(H.sum(2,keepdims=True)+10))
    def ll(s,C,pos):
        c=np.searchsorted(EDG,C,side='right')-1;L=sum(s.T[:,i,pos[:,i],c[:,i]] for i in range(len(s.num))).T if s.num else np.zeros((len(C),10));return L
DN,TV,AR=os.environ.get('DENS','d1'),os.environ.get('TV','tv3'),os.environ.get('AR','ar1')
def dens(n,rep):
    """all explicit densities of one table and half split: 0-3 marginal, ARF, CART, RF | then TVAE at three sharpness levels | then ARGN density, token, histogram marginal, out-of-range"""
    A=[np.load(f'scratch/donorlink/dens/{d}/{n}_{rep}.npz') for d in (DN,TV,AR) if d];return {k:np.nan_to_num(np.column_stack([a[k] for a in A]),neginf=-1e3) for k in A[0].files}
def feat(e):
    F=[e[:,0],*(e[:,1:4]-e[:,:1]).T,e[:,1]-e[:,2],e[:,2]-e[:,3]];o=4
    if TV:T=e[:,o:o+3];F+=[T[:,2]-e[:,1],T[:,0]-e[:,1],T[:,2]-T[:,0]];o+=3
    if AR:
        a=e[:,o:o+4];F+=[a[:,0]-e[:,1],a[:,0]-a[:,2],e[:,1]-a[:,2],a[:,3]]
        if TV:F+=[a[:,0]-T[:,2],T[:,2]-a[:,2]]
    return np.column_stack(F)
if __name__=='__main__':
    tag,sh,m,reps=sys.argv[1:5];m=int(m);i0,k=map(int,sh.split('/'));EX=int(os.environ.get('EXTRA','2'));out=Path('scratch/g6hunt/pred')/tag;out.mkdir(parents=True,exist_ok=True)
    clf=Fast(model_path=os.environ.get('CK') or CKPT,allow_auto_download=False,device='cuda',n_estimators=4,batch_size=1,random_state=0,n_jobs=1,norm_methods=['none','power'],use_amp=True,kv_cache=False)
    LT=os.environ['TABS'].split(',') if os.environ.get('TABS') else [n for n in TABLES if not os.environ.get('LAB') or (read_table(n).y>0).any()]
    LT=sorted(LT,key=lambda n:-read_table(n).x.shape[1])
    for n in LT[i0::k]:
        if (out/f'{n}.npz').exists():continue
        t0=time.time();t=read_table(n);s=split(t);cols=list(t.x.columns);num=list(t.num);ref=t.x.iloc[np.sort(s.ref)][cols].reset_index(drop=True);q=t.x.iloc[s.query][cols];P=[];LL=[]
        F={g:frame(n,g,cols,ref,num) for g in(3,6,7,8,9)};MK={g:ends(F[g],num) if g in(6,7) and num else None for g in F}
        for rep in range(int(reps)):
            a,b_=halves_of(n,rep,len(ref));A,B=ref.iloc[a],ref.iloc[b_];h=pd.read_parquet(HALF/f'{n}_{rep}.parquet');r=np.random.default_rng([rep,int(n[1:]),7]);jb=r.permutation(len(B))[:m];X=[B[cols].iloc[jb]];MM=[None];dz=dens(n,rep);DD=[dz['B'][jb]]
            for g in range(1,10):
                if g in(1,2,4,5):w=np.flatnonzero(h['__g'].to_numpy()==g);j=w[r.permutation(len(w))[:m]];X.append(h.iloc[j][cols]);MM.append(None);DD.append(dz['h'][j])
                else:j=r.permutation(len(F[g]))[:m];X.append(F[g].iloc[j][cols]);MM.append(None if MK[g] is None else MK[g][j]);DD.append(dz[f'g{g}'][j])
            y=np.repeat(np.arange(10),[len(x) for x in X]);DD.append(dz['q']);DF=[feat(e) for e in DD]
            if num:
                at=Atoms(A,num);R=[at.raw(x,M) for x,M in zip(X,MM)];at.fit(dict(enumerate(R)));Q=at.raw(q);S=[at.ll(*z) for z in R]+[at.ll(*Q)];LL.append(S[-1]);S=[np.maximum(z-z.max(1,keepdims=True),-12)[:,[1,3,5,6,7,8,9]] for z in S];CC=[np.log2(1+np.minimum(z[0],31)) for z in R+[Q]]
                keep=[i for i in range(len(num)) if (R[0][0][:,i]==0).mean()<.97]
            for mode in ('raw','rank'):
                Z=encode_table([ref]+X+[q],t,mode,len(ref))[1:]
                if EX and num:Z=[np.column_stack([z]+([c[:,keep]] if EX==1 else [])+[w]).astype('f') for z,c,w in zip(Z,CC,S)]
                Z=[np.column_stack([z,e]).astype('f') for z,e in zip(Z,DF)]
                clf.fit(np.vstack(Z[:-1]),y);P.append(np.vstack([clf.predict_proba(Z[-1][i:i+2048]) for i in range(0,len(q),2048)]))
        np.savez_compressed(out/f'{n}.npz',P=np.stack(P).astype('f'),LL=np.mean(LL,0).astype('f') if LL else np.zeros((len(q),10),'f'));print(n,len(y),Z[0].shape[1],f'{time.time()-t0:.0f}s {torch.cuda.max_memory_allocated()/1e9:.1f}GB',flush=True)
