"""TabDDPM (G6) in disjoint worlds (worlds.py): for each of five settings one model per split and fold (eight at once). Saturated values are moved to the hidden limits. Code of run() as in fastddpm.py, with explicit training rows (IDX).
usage: REPOFF=.. ddpmz.py POOLSET rows_per_copy scored_rows_per_copy seed tables|all"""
import sys,time,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,torch,math
from pathlib import Path
from sklearn.preprocessing import QuantileTransformer
from src.data import read_table,TABLES
from src.split import split
from scratch.donorlink.smv import hs
torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high');dev='cuda'
SIM=Path('scratch/donorlink/sim')
IDX,LIM=[],[]
EXT2={('T05','f02'):'bottom',('T05','f03'):'none',('T05','f14'):'none',('T05','f20'):'bottom',('T10','f02'):'bottom',('T11','f01'):'top',('T11','f02'):'bottom',('T11','f04'):'bottom',('T11','f10'):'top',('T13','f07'):'none'}
EXT={('T02','f05'):(None,'L_RARE'),('T02','f16'):('L104','L996'),('T10','f02'):('L997','L_RARE'),('T10','f19'):(None,'L_RARE'),('T10','f20'):('L567','L339'),('T10','f21'):('L624','L729'),('T25','f08'):('L797','L232'),('T27','f05'):('L515','L913')}
DEF=dict(steps='5000',ep='0',hid='256',lay='3',lr='.002',wd='1e-4',bs='1024',T='1000',sch='cosine',ann='1',ema='0',cat='multi',f='1',emb='128',nq='30',drop='0',clip='0',arch='mlp',act='relu',cw='T',inp='log',gs='1',var='large',bz='0',hc='0')
def ncard(v):
    """estimated cardinality before rare levels (<1%) were merged into L_RARE"""
    r=float((v=='L_RARE').mean());return v.nunique()-(r>0)+(max(1,int(np.ceil(r/.005))) if r>0 else 0)
def parse(s):p=dict(DEF);p.update(dict(a.split('=') for a in s.split(';') if a));return p
class BL:
    def __init__(s,K,i,o,g):b=1/math.sqrt(i);s.W=((torch.rand(K,i,o,device=dev,generator=g)*2-1)*b).requires_grad_();s.b=((torch.rand(K,1,o,device=dev,generator=g)*2-1)*b).requires_grad_()
    def __call__(s,x):return torch.baddbmm(s.b,x,s.W)
    def p(s):return[s.W,s.b]
class Net:
    def __init__(s,K,d,hid,lay,emb,g,drop=0.,arch='mlp',act='relu'):
        s.arch=arch;s.act=dict(relu=torch.relu,silu=torch.nn.functional.silu,gelu=torch.nn.functional.gelu)[act]
        s.proj=BL(K,d,emb,g);s.t1=BL(K,emb,emb,g);s.t2=BL(K,emb,emb,g);z=[emb]+[hid]*lay;s.L=[BL(K,z[i],z[i+1],g) for i in range(lay)] if arch=='mlp' else [BL(K,emb if i==0 else hid,hid,g) for i in range(1)]+[BL(K,hid,hid,g) for _ in range(2*lay)];s.out=BL(K,z[-1],d,g);m=emb//2;s.fs=torch.exp(-math.log(10000)/m*torch.arange(m,device=dev,dtype=torch.float32));s.drop=drop
    def params(s):return [q for l in [s.proj,s.t1,s.t2,*s.L,s.out] for q in l.p()]
    def __call__(s,x,t,train=False):
        a=t[...,None].float()*s.fs;e=s.t2(torch.nn.functional.silu(s.t1(torch.cat([a.cos(),a.sin()],-1))));h=s.proj(x)+e
        if s.arch!='mlp':
            h=s.L[0](h);ln=(lambda v:torch.nn.functional.layer_norm(v,v.shape[-1:])) if s.arch=='resln' else (lambda v:v)
            for i in range(1,len(s.L),2):h=h+s.L[i+1](s.act(s.L[i](ln(h))))
            return s.out(s.act(ln(h)))
        for l in s.L:
            h=s.act(l(h))
            if s.drop and train:h=torch.nn.functional.dropout(h,s.drop)
        return s.out(h)
def betas(sch,T):
    if sch=='linear':sc=1000/T;return np.linspace(sc*1e-4,min(sc*.02,.999),T)
    f=lambda t:math.cos((t+.008)/1.008*math.pi/2)**2;return np.array([min(1-f((i+1)/T)/f(i/T),.999) for i in range(T)])
def run(t,ref,cfg,K,N,seed,verbose=False):
    p=parse(cfg)
    if int(p['hc'])>0:
        # categorical columns with more than hc levels are integer codes (sorted labels) handled as numeric columns; L_RARE goes to the bottom or the top code
        from types import SimpleNamespace as NS
        hi=[c for c in t.cat if ncard(ref[c])>int(p['hc'])];r0=np.random.default_rng([seed,t.index,9]);R2=ref.copy();lv={}
        for c in hi:
            u=[x for x in sorted(ref[c].unique()) if x!='L_RARE'];rr=(ref[c]=='L_RARE').to_numpy()
            if rr.any():
                # L_RARE = many rare original levels merged after generation: give each such row a virtual level (about .5% of rows each) at a random place in the code order
                mv=max(1,int(np.ceil(rr.mean()/.005)));side=EXT2.get((f'T{t.index:02d}',c));pos=r0.uniform(-.5,len(u)-.5,mv)
                if side=='bottom':pos=np.where(pos>len(u)-1,len(u)-1-r0.random(mv),pos);pos[0]=-.4
                if side=='top':pos=np.where(pos<0,r0.random(mv),pos);pos[0]=len(u)-.6
                if side=='none':pos=np.clip(pos,.1,len(u)-1.1)
                al_=sorted([(float(i),x) for i,x in enumerate(u)]+[(float(q),f'~{k}') for k,q in enumerate(pos)]);names=[x for _,x in al_];z=ref[c].to_numpy(object).copy();z[rr]=[f'~{k}' for k in r0.integers(0,mv,rr.sum())];R2[c]=pd.Categorical(z,categories=names).codes.astype(float);lv[c]=np.array(['L_RARE' if x[0]=='~' else x for x in names],object)
            else:lv[c]=np.array(u,object);R2[c]=pd.Categorical(ref[c],categories=u).codes.astype(float)
        lo=[c for c in t.cat if c not in hi];x,n,st=run(NS(num=t.num+hi,cat=lo,index=t.index,y=t.y),R2[t.num+hi+lo],cfg+';hc=0',K,N,seed)
        for c in hi:x[c]=lv[c][np.clip(np.rint(x[c].to_numpy(float)),0,len(lv[c])-1).astype(int)]
        return x[list(ref.columns)+['__k','__e']],n,st
    if p['cat']=='ord':
        # categories as integer codes treated like numeric columns; code order: extremes given in EXT (from saturated rows), remaining levels in a random order
        from types import SimpleNamespace as NS
        r0=np.random.default_rng([seed,t.index,9]);R2=ref.copy();lv={}
        for c in t.cat:
            u=sorted(ref[c].unique());a,b_=EXT.get((t.name if hasattr(t,'name') else f'T{t.index:02d}',c),(None,None));mid=[x for x in u if x not in(a,b_)];mid=[mid[i] for i in r0.permutation(len(mid))];lv[c]=np.array(([a] if a in u else [])+mid+([b_] if b_ in u else []),object);R2[c]=pd.Categorical(ref[c],categories=lv[c]).codes.astype(float)
        cols=list(ref.columns);x,n,st=run(NS(num=t.num+t.cat,cat=[],index=t.index,y=t.y),R2[t.num+t.cat],cfg.replace('cat=ord','cat=multi'),K,N,seed)
        for c in t.cat:x[c]=lv[c][np.clip(np.rint(x[c].to_numpy(float)),0,len(lv[c])-1).astype(int)]
        V=x[t.num].to_numpy(float);return x[cols+['__k','__e']],n,st
    if p['cat']=='bits':
        # analog bits: category code (sorted labels) -> ceil(log2 C) values in {-gs,+gs}, plain Gaussian diffusion; decode by sign, out-of-range codes clipped to the last level
        d0=len(t.num);lev={c:np.array(sorted(ref[c].unique())) for c in t.cat};nb={c:max(1,int(np.ceil(np.log2(max(2,len(lev[c])))))) for c in t.cat};gsc=float(p['gs']);BC=[]
        for c in t.cat:
            z=np.searchsorted(lev[c],ref[c]);BC.append(gsc*((z[:,None]>>np.arange(nb[c])[::-1])&1) if p['bz']=='1' else gsc*(2*((z[:,None]>>np.arange(nb[c])[::-1])&1)-1))
        return run_bits(t,ref,p,K,N,seed,lev,nb,np.hstack(BC).astype(float) if BC else np.zeros((len(ref),0)))
    num,cat=t.num,t.cat;d=len(num);rng=np.random.default_rng([seed,t.index]);n=len(IDX[0]);T=int(p['T']);g=torch.Generator(device=dev);g.manual_seed(seed*1000+t.index);bs=min(int(p['bs']),n);steps=int(p['steps']) if not int(p['ep']) else int(p['ep'])*max(1,math.ceil(n/int(p['bs'])))
    lev={c:np.array(sorted(ref[c].unique())) for c in cat};card=[len(lev[c]) for c in cat];q=len(cat);mc=max(card) if q else 1;QT=[];Z=[];C=[];HS=[]
    for k in range(K):
        H=ref.iloc[IDX[k]];HS.append(H);LIM.append((H[num].min().to_numpy(float),H[num].max().to_numpy(float)));qt=QuantileTransformer(n_quantiles=max(min(n//int(p['nq']),1000),10),output_distribution='normal',subsample=10**9,random_state=0).fit(H[num].to_numpy(float));QT.append(qt);Z.append(qt.transform(H[num].to_numpy(float)));C.append(np.column_stack([np.searchsorted(lev[c],H[c]) for c in cat]) if q else np.zeros((n,0),int))
    Z=torch.tensor(np.stack(Z),dtype=torch.float32,device=dev);C=torch.tensor(np.stack(C),dtype=torch.long,device=dev)
    b=betas(p['sch'],T);al=1-b;la=np.log(al);lc=np.cumsum(la);f64=lambda x:torch.tensor(x,dtype=torch.float32,device=dev);l1m=lambda a:np.log(-np.expm1(np.minimum(a,-1e-40))+1e-40);LA,L1A,LC,L1C=map(f64,(la,l1m(la),lc,l1m(lc)));ac=np.exp(lc);acp=np.r_[1.,ac[:-1]];SA,S1=f64(np.sqrt(ac)),f64(np.sqrt(1-ac));pv=b*(1-acp)/(1-ac);var=np.r_[pv[1] if T>1 else b[0],b[1:]];SD=f64(np.sqrt(var))
    # x_{t-1} mean written directly in eps form: (x - b/sqrt(1-ac) eps)/sqrt(al)
    M1,M2=f64(1/np.sqrt(al)),f64(b/np.sqrt(1-ac)/np.sqrt(al))
    multi=p['cat']=='multi' and q>0;hot=p['inp']=='hot';mask=torch.zeros(q,mc,device=dev,dtype=torch.bool)
    for j,c in enumerate(card):mask[j,:c]=True
    lC=torch.log(torch.tensor(card,dtype=torch.float32,device=dev))[:,None] if q else None;flat=mask.reshape(-1).nonzero()[:,0] if q else None;NEG=-69.;dc=len(flat) if q else 0
    oh=lambda c:torch.where(torch.nn.functional.one_hot(c,mc).bool(),0.,NEG)            # [..,q,mc] log one-hot
    ex=lambda v,t,k:v[t].reshape(t.shape+(1,)*k)
    qpred=lambda x,t:torch.logaddexp(x+ex(LC,t,2),ex(L1C,t,2)-lC)
    qone=lambda x,t:torch.logaddexp(x+ex(LA,t,2),ex(L1A,t,2)-lC)
    big=lambda x:x.masked_fill(~mask,-1e4)
    def post(l0,lt,t):
        ev=torch.where((t==0)[...,None,None],l0,qpred(l0,(t-1).clamp_min(0)));u=big(ev+qone(lt,t));return u-u.logsumexp(-1,keepdim=True)
    pick=lambda L:torch.zeros(L.shape[:-1]+(q*mc,),device=dev).index_copy_(-1,flat,L).reshape(L.shape[:-1]+(q,mc))
    gs=lambda L:(big(L)-torch.log(-torch.log(torch.rand(L.shape,device=dev,generator=g)+1e-30)+1e-30)).argmax(-1)
    net=Net(K,d+dc,int(p['hid']),int(p['lay']),int(p['emb']),g,float(p['drop']),p['arch'],p['act']);P=net.params();lr=float(p['lr']);opt=torch.optim.AdamW(P,lr=torch.tensor(lr,device=dev),weight_decay=float(p['wd']),fused=True);er=float(p['ema']);E=[x.detach().clone() for x in P] if er else None;ka=torch.arange(K,device=dev)[:,None]
    ep=torch.stack([torch.randperm(n,device=dev,generator=g) for _ in range(K)]);pos=0
    for i in range(steps):
        if int(p['ep']):
            if pos>=n:ep=torch.stack([torch.randperm(n,device=dev,generator=g) for _ in range(K)]);pos=0
            ix=ep[:,pos:pos+int(p['bs'])];pos+=int(p['bs'])
        else:ix=torch.randint(0,n,(K,bs),device=dev,generator=g)
        B=ix.shape[1];x0=Z[ka,ix];tt=torch.randint(0,T,(K,B),device=dev,generator=g);loss=0.;nz=torch.randn(x0.shape,device=dev,generator=g);xt=ex(SA,tt,1)*x0+ex(S1,tt,1)*nz
        if multi:l0=oh(C[ka,ix]);lt=oh(gs(qpred(l0,tt)));inp=torch.cat([xt,(lt.exp() if hot else lt).flatten(-2)[...,flat]],-1)
        elif q:o0=float(p['gs'])*torch.nn.functional.one_hot(C[ka,ix],mc).float().flatten(-2)[...,flat];nc=torch.randn(o0.shape,device=dev,generator=g);inp=torch.cat([xt,ex(SA,tt,1)*o0+ex(S1,tt,1)*nc],-1)
        else:inp=xt
        out=net(inp,tt,True)
        if multi or not q:loss=((out[...,:d]-nz)**2).mean((1,2)).sum() if d else 0.
        else:loss=((out-torch.cat([nz,nc],-1))**2).mean((1,2)).sum()
        if multi:
            lp=torch.log_softmax(big(pick(out[...,d:])),-1);mp=post(lp,lt,tt);tp=post(l0,lt,tt);kl=(tp.exp()*(tp-mp)).masked_fill(~mask,0).sum((-1,-2));nll=-(l0.exp()*mp).masked_fill(~mask,0).sum((-1,-2));loss=loss+(torch.where(tt==0,nll,kl)*(T if p['cw']=='T' else float(p['cw']))/q).mean(1).sum()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if int(p['ann']):opt.param_groups[0]['lr'].fill_(lr*(1-(i+1)/steps))
        if er:torch._foreach_lerp_(E,[x.detach() for x in P],1-er)
    if er:
        with torch.no_grad():
            for a,e in zip(P,E):a.copy_(e)
    with torch.no_grad():
        x=torch.randn(K,N,d,device=dev,generator=g);c=torch.stack([torch.randint(0,k_,(K,N),device=dev,generator=g) for k_ in card],-1) if q else None;xc=torch.randn(K,N,dc,device=dev,generator=g) if q and not multi else None
        for s in range(T-1,-1,-1):
            tt=torch.full((K,N),s,device=dev);lt=oh(c) if multi else None;o=net(torch.cat([x]+([(lt.exp() if hot else lt).flatten(-2)[...,flat]] if multi else [xc] if q else []),-1),tt);z=torch.randn(x.shape,device=dev,generator=g) if s else 0.
            x=M1[s]*x-M2[s]*o[...,:d]+SD[s]*z
            if multi:c=gs(post(torch.log_softmax(big(pick(o[...,d:])),-1),lt,tt))
            elif q:xc=M1[s]*xc-M2[s]*o[...,d:]+SD[s]*(torch.randn(xc.shape,device=dev,generator=g) if s else 0.)
        if q and not multi:c=big(pick(xc)).argmax(-1)
    x=x.double().nan_to_num(0,1e9,-1e9).clamp(-1e9,1e9).cpu().numpy();c=c.cpu().numpy() if q else None;R=[]
    for k in range(K):
        V=QT[k].inverse_transform(x[k]);f=pd.DataFrame(V,columns=num)
        for j,cc in enumerate(cat):f[cc]=lev[cc][c[k][:,j]]
        lo,hi=HS[k][num].min().to_numpy(float),HS[k][num].max().to_numpy(float);e=((np.abs(V-lo)<=1e-9*(1+np.abs(lo)))|(np.abs(V-hi)<=1e-9*(1+np.abs(hi)))).sum(1);R.append(f[list(ref.columns)].assign(__k=k,__e=e/max(d,1)))
    return pd.concat(R,ignore_index=True),n,steps
def run_bits(t,ref,p,K,N,seed,lev,nb,B):
    num=t.num;d=len(num);rng=np.random.default_rng([seed,t.index]);n=min(len(ref),hs(t,float(p['f'])));T=int(p['T']);g=torch.Generator(device=dev);g.manual_seed(seed*1000+t.index);bs=min(int(p['bs']),n);steps=int(p['steps']) if not int(p['ep']) else int(p['ep'])*max(1,math.ceil(n/int(p['bs'])))
    QT=[];Z=[];HS=[]
    for k in range(K):
        ix=np.sort(rng.choice(len(ref),n,replace=False));H=ref.iloc[ix];HS.append(H);qt=QuantileTransformer(n_quantiles=max(min(n//int(p['nq']),1000),10),output_distribution='normal',subsample=10**9,random_state=0).fit(H[num].to_numpy(float));QT.append(qt);Z.append(np.hstack([qt.transform(H[num].to_numpy(float)),B[ix]]))
    Z=torch.tensor(np.stack(Z),dtype=torch.float32,device=dev);D=Z.shape[2];b=betas(p['sch'],T);al=1-b;ac=np.cumprod(al);acp=np.r_[1.,ac[:-1]];f=lambda x:torch.tensor(x,dtype=torch.float32,device=dev);SA,S1=f(np.sqrt(ac)),f(np.sqrt(1-ac));pv=b*(1-acp)/(1-ac);SD=f(np.sqrt(np.r_[pv[1],b[1:]] if p.get('var','large')=='large' else np.maximum(pv,1e-20)));M1,M2=f(1/np.sqrt(al)),f(b/np.sqrt(1-ac)/np.sqrt(al))
    net=Net(K,D,int(p['hid']),int(p['lay']),int(p['emb']),g,float(p['drop']),p['arch'],p['act']);P=net.params();lr=float(p['lr']);opt=torch.optim.AdamW(P,lr=torch.tensor(lr,device=dev),weight_decay=float(p['wd']),fused=True);er=float(p['ema']);E=[x.detach().clone() for x in P] if er else None;ka=torch.arange(K,device=dev)[:,None];pos=n;ep=None
    for i in range(steps):
        if int(p['ep']):
            if pos>=n:ep=torch.stack([torch.randperm(n,device=dev,generator=g) for _ in range(K)]);pos=0
            ix=ep[:,pos:pos+int(p['bs'])];pos+=int(p['bs'])
        else:ix=torch.randint(0,n,(K,bs),device=dev,generator=g)
        x0=Z[ka,ix];tt=torch.randint(0,T,ix.shape,device=dev,generator=g);nz=torch.randn(x0.shape,device=dev,generator=g);o=net(SA[tt][...,None]*x0+S1[tt][...,None]*nz,tt,True);loss=((o-nz)**2).mean((1,2)).sum();opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if int(p['ann']):opt.param_groups[0]['lr'].fill_(lr*(1-(i+1)/steps))
        if er:torch._foreach_lerp_(E,[x.detach() for x in P],1-er)
    if er:
        with torch.no_grad():
            for a,e in zip(P,E):a.copy_(e)
    with torch.no_grad():
        x=torch.randn(K,N,D,device=dev,generator=g)
        for s in range(T-1,-1,-1):
            o=net(x,torch.full((K,N),s,device=dev));x=M1[s]*x-M2[s]*o+(SD[s]*torch.randn(x.shape,device=dev,generator=g) if s else 0.)
    x=x.double().nan_to_num(0,1e9,-1e9).clamp(-1e9,1e9).cpu().numpy();R=[]
    for k in range(K):
        V=QT[k].inverse_transform(x[k][:,:d]);fr=pd.DataFrame(V,columns=num);j=d
        for c in t.cat:q=(x[k][:,j:j+nb[c]]>(float(p['gs'])/2 if p['bz']=='1' else 0)).astype(int)@(1<<np.arange(nb[c])[::-1]);j+=nb[c];fr[c]=lev[c][np.minimum(q,len(lev[c])-1)]
        lo,hi=HS[k][num].min().to_numpy(float),HS[k][num].max().to_numpy(float);e=((np.abs(V-lo)<=1e-9*(1+np.abs(lo)))|(np.abs(V-hi)<=1e-9*(1+np.abs(hi)))).sum(1);R.append(fr[list(ref.columns)].assign(__k=k,__e=e/max(d,1)))
    return pd.concat(R,ignore_index=True),n,steps
CFGS=['cat=gauss;hc=10;lay=2;lr=.001;T=100;steps=2000;f=1.0','cat=gauss;hc=10;lay=2;lr=.001;T=100;steps=2000;f=1.2','cat=gauss;hc=10;lay=2;lr=.001;T=100;steps=1500;f=1.1','cat=ord;lay=2;lr=.001;T=100;steps=2000;f=1.1','cat=gauss;hc=10;lay=2;lr=.001;T=100;steps=2000;f=1.0']
def hidden(V,n,lo,hi,b):
    """saturated values sit at the limits of the training sample; move them to the hidden sample's limits (scratch/g6_bounds.npz) where those are known"""
    if n+'_lo' not in b.files:return V
    eq=lambda a,c:np.abs(a-c)<=1e-9*(1+np.abs(c));A,B=eq(V,lo),eq(V,hi);bl,bh=b[n+'_lo'].astype(float),b[n+'_hi'].astype(float);V=V.copy()
    for j in range(V.shape[1]):
        if np.isfinite(bl[j]):V[A[:,j]|(V[:,j]<bl[j]),j]=bl[j]
        if np.isfinite(bh[j]):V[B[:,j]|(V[:,j]>bh[j]),j]=bh[j]
    return V
if __name__=='__main__':
    from scratch.donorlink.worlds import size,sample,allpos,ORDER
    OUT,N,NP,seed,tabs=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5];out=SIM/OUT/'g6';out.mkdir(parents=True,exist_ok=True);BD=np.load('scratch/g6_bounds.npz',allow_pickle=True)
    for n in (ORDER if tabs=='all' else tabs.split(',')):
        f=out/f'{n}.parquet';cl=out/f'{n}.claim'
        if f.exists():continue
        try:cl.open('x').close()
        except FileExistsError:continue
        t0=time.time();t=read_table(n);P=allpos(n);ref=t.x.iloc[P].reset_index(drop=True);num=list(t.num);O=[];st=[]
        for i,cfg in enumerate(CFGS):
            m=size(n,float(parse(cfg)['f']));IDX[:]=[np.searchsorted(P,sample(n,w//2,w%2,m,[seed,t.index,i,w])) for w in range(8)];LIM.clear();x,h,_=run(t,ref,cfg,8,N,seed*10+i);k=x['__k'].to_numpy();e=x['__e'].to_numpy();x=x.drop(columns='__e')
            if num:
                V=x[num].to_numpy(float).copy();LM=LIM[-8:]
                for w in range(8):q=np.flatnonzero(k==w);V[q]=hidden(V[q],n,LM[w][0][:len(num)],LM[w][1][:len(num)],BD)
                x[num]=V
            x['__r'],x['__c'],x['__p']=k//2,k%2,(x.groupby('__k').cumcount()<NP).astype(int);x['__k']=k+8*i;O.append(x);st.append((e>=.5).mean())
        x=pd.concat(O,ignore_index=True)
        for c in t.cat:x[c]=x[c].astype(str)
        x.to_parquet(f);print(OUT,n,'H',h,'rows',len(x),'saturated rows by setting',np.round(st,2).tolist(),f'{time.time()-t0:.0f}s',flush=True)
