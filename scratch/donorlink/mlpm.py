"""mlpl.py plus the comparison with the sister tables as further inputs (LK=1: scratch/links/lk/z<N>_<T>.npy, made by scratch/links/lk.py). mlpz.py for many batches: every batch is scaled and moved to the graphics card as soon as it is read (mean and spread of the inputs from the first NB batches), so the main memory never holds more than NB batches. Same networks, seeds and options.
Ensembles of small dense networks per table on the network data (ctdat.py: evidence per column, shared evidence, cache columns, all flattened). K members are trained at once with batched weights, each on its own class-balanced batches with its own dropout; the summed log densities enter the output directly.
usage: mlpl.py "DATA[@splits][:classes];.." TAG zev|full tables|all STEPS SEED ; env TEST (zev: this batch's splits 0,1 are held out, default last), QD (full: batches whose query rows are predicted), K HID LAY LR DO DI WD BR FT (feature blocks: t tokens, g shared, c cache columns), PLE (0; number of quantile steps per input: every input also enters as a piecewise linear code of its quantile bins), MIX (0; 1 = every training row is a random mixture of two rows of its class), NOI (0; noise added to the scaled inputs), CLEAN (0; 1 = the members that score a fold of the test rows never train on simulated copies of its rows, parents.py; zev: no copies of hold-out reals at all), SCL (0; > 0: every input and every step of its quantile code gets a learnt weight, start 1, with SCL times the learning rate and no weight decay; the network can turn down useless inputs), NINE (0; 1 = only the nine generators, no real rows: attribution only, probability 0 for class 0), UW (1; factor on the weight of the query rows used as reals: they are in all four splits of a batch, a visible real only in one, so .25 gives every real row the same weight), TWW (1; the rows of twin batches, number 500 and up, stand TWW times in the row lists; missing inputs become the mean), LSW (0; > 0: a query row that was in the list of further real rows of a batch, so a source of its simulated copies, joins class 0 in each split of this batch with this weight instead of UW x P(real); .5 = the weight it has among the sources), FREE (0; 1 = full mode with NINE=1: a test row that was in no list of further real rows of the training batches, so never a source of simulated copies, is predicted by all members)
zev -> scratch/donorlink/zev/TAG (as zeval.py) ; full -> scratch/g6hunt/pred/TAG"""
import sys,os,time,math;import numpy as np,torch,torch.nn.functional as Fn
from pathlib import Path
SPEC,TAG,MODE,TB,STEPS,SEED=sys.argv[1:7];STEPS,SEED=int(STEPS),int(SEED);E=lambda k,v:type(v)(os.environ.get(k,v));K,HID,LAY,LR,DO,DI,WD,BR=E('K',8),E('HID',384),E('LAY',3),E('LR',1e-3),E('DO',.3),E('DI',.2),E('WD',.05),E('BR',640);FT=E('FT','tgc');FO=E('FOLDS',2);NB=E('NB',3);PLE=E('PLE',0);MIX,NOI,CLEAN,UW,NINE,FREE=E('MIX',0),E('NOI',0.),E('CLEAN',0),E('UW',1.),E('NINE',0),E('FREE',0);LSW=E('LSW',0.);TWW=E('TWW',1);dv='cuda';CT=Path('scratch/donorlink/ct')
from src.data import TABLES,read_table
from scratch.donorlink import savem as SM
from scratch.donorlink.g8ok import keep
from src.split import split
SP=[]
for s in SPEC.split(';'):a,_,c=s.partition(':');a,_,r=a.partition('@');SP.append((a,[int(v) for v in r.split(',')] if r else [0,1,2,3],[int(v) for v in c.split(',')] if c else list(range(10))))
TEST=os.environ.get('TEST',SP[-1][0]);QD=os.environ['QD'].split(',') if os.environ.get('QD') else list(dict.fromkeys(a for a,_,c in SP if len(c)==10));TT=[T for T in (TABLES if TB=='all' else TB.split(',')) if any((CT/a/f'{T}.npz').exists() for a,_,c in SP if len(c)==10)]
LKD=Path(os.environ.get('LKDIR','scratch/links/lk'));LK=E('LK',0);SCL=E('SCL',0.);PB=2048 if PLE else 8192
def lkadd(z,d,T):
    if LK and (Path('scratch/links/lk')/f'{T}.on').exists():z=dict(z);z['lk']=np.load(LKD/f"z{d.split('z')[-1]}_{T}.npy");assert len(z['lk'])==len(z['g'])
    return z
def flat(z,w):
    o=[];n=len(w)
    if 'lk' in z:o.append(z['lk'][w].astype('f4'))
    if 't' in FT:o.append(z['tok'][w].reshape(n,-1))
    if 'g' in FT:o.append(z['glo'][w])
    if 'c' in FT:o.append(z['tab'][w])
    return np.concatenate(o,1).astype('f4')
def parents(d,T):
    z=np.load(f"scratch/donorlink/vs/par/z{d.split('z')[-1]}_{T}.npz");return np.concatenate([z[f'p{q}'] for q in range(4)])
class Lin:
    def __init__(s,i,o,g,sc=1.):s.W=((torch.rand(K,i,o,device=dv,generator=g)*2-1)*sc*math.sqrt(3/i)).requires_grad_();s.b=torch.zeros(K,1,o,device=dv,requires_grad=True)
    def __call__(s,x):return torch.baddbmm(s.b,x,s.W)
class Net:
    def __init__(s,F,g,ed=None):s.ed=ed;z=[F*(1+PLE)]+[HID]*LAY;s.L=[Lin(z[i],z[i+1],g) for i in range(LAY)];s.N=[(torch.ones(K,1,HID,device=dv,requires_grad=True),torch.zeros(K,1,HID,device=dv,requires_grad=True)) for _ in range(LAY)];s.o=Lin(HID,10,g,.1);s.a=torch.full((K,1,10),.5,device=dv,requires_grad=True);s.sc=torch.ones(K,1,z[0],device=dv,requires_grad=True) if SCL else None
    def P(s):return [l.W for l in s.L+[s.o]],[l.b for l in s.L+[s.o]]+[q for n in s.N for q in n]+[s.a]
    def __call__(s,x,H,train):
        dm=(torch.rand(x.shape,device=dv)>=DI)/(1-DI) if train and DI>0 else None
        if PLE:t=((x[...,None]-s.ed[0])/s.ed[1]).clamp(0,1)*2-1;t=t if dm is None else t*dm[...,None]
        if dm is not None:x=x*dm
        h=torch.cat([x,t.flatten(-2)],-1) if PLE else x
        if s.sc is not None:h=h*s.sc
        for i,(l,(g_,b_)) in enumerate(zip(s.L,s.N)):
            u=l(h);u=Fn.layer_norm(u,u.shape[-1:])*g_+b_;u=Fn.gelu(u)
            if train and DO>0:u=u*(torch.rand(u.shape,device=dv)>=DO)/(1-DO)
            h=u if i==0 else h+u
        o=s.o(h)+s.a*H;return torch.cat([torch.full_like(o[...,:1],-30.),o[...,1:]],-1) if NINE else o
def one(T):
    t0=time.time();XG,HG,Y,U,FD,TE,QU,buf,PA=[],[],[],[],[],[],[],[],[];TF=[];nrm={}
    def tr(x):return np.nan_to_num(np.clip((x[:,nrm['kp']].astype('f4')-nrm['mu'][nrm['kp']])/nrm['sd'][nrm['kp']],-5,5),nan=0.).astype('f2')
    def push(x,h):
        if nrm:XG.append(torch.tensor(tr(x),device=dv));HG.append(torch.tensor(np.asarray(h,'f4'),device=dv))
        else:buf.append((x,h))
    def scale():
        n=sum(len(x) for x,_ in buf);mu=sum(x.sum(0,dtype='f8') for x,_ in buf)/n;sd=np.sqrt(np.maximum(sum((x.astype('f8')**2).sum(0) for x,_ in buf)/n-mu**2,0));nrm.update(mu=mu.astype('f4'),sd=sd.astype('f4'),kp=sd>1e-4)
        for x,h in buf:push(x,h)
        buf.clear()
    y=np.asarray(read_table(T).y)[split(read_table(T)).query];fold=np.full(len(y),-1);ND=[];te=np.flatnonzero(y<=0);fold[te]=np.random.default_rng([SEED,int(T[1:]),78]).permutation(len(te))%FO
    for d,rs,cl in SP:
        f=CT/d/f'{T}.npz'
        if not f.exists():continue
        if not nrm and len(ND)==NB:scale()
        ND.append(d)
        z=np.load(f);z=lkadd({k:z[k] for k in('tok','glo','tab','g','r','k')},d,T);g,r=z['g'],z['r'];kp8=keep(d,T,g,z['k']);hi=z['glo'].shape[1]-21;w=np.flatnonzero((g<99)&kp8&np.isin(g,cl)&np.isin(r,rs)&~((MODE=='zev')&(d==TEST)&(r<2)));push(flat(z,w),z['glo'][w][:,hi:hi+10]*5);Y.append(g[w]);TF.append(np.full(len(w),int(d.split('z')[-1])>=500));U.append(np.ones(len(w)));FD.append(np.full(len(w),-1));PA.append(parents(d,T)[w] if CLEAN else np.full((len(w),2),-1))
        # unlabelled test rows as further reals, weight = probability of being real (PSEUDO=soft) or the nearly certain ones (PSEUDO=.95)
        if os.environ.get('PSEUDO'):
            from scratch.donorlink.zeval import pseudo
            j,u=pseudo(T,MODE!='zev');uq=np.where(np.isin(j,np.load(f'scratch/donorlink/aug{d[2:]}.npz')[T+'_e']),LSW,u*UW) if LSW else u*UW
            for q in rs:
                if MODE=='zev' and d==TEST and q<2:continue
                w=np.flatnonzero((g==99)&(r==q))[j];push(flat(z,w),z['glo'][w][:,hi:hi+10]*5);Y.append(np.zeros(len(w),g.dtype));TF.append(np.zeros(len(w),bool));U.append(uq);FD.append(fold[j]);PA.append(np.full((len(w),2),-1))
        if MODE=='zev' and d==TEST:w=np.flatnonzero(((g==99)|(g>0))&(r<2)&kp8);TE.append((flat(z,w),z['glo'][w][:,hi:hi+10]*5,g[w],r[w]))
        if MODE!='zev' and d in QD and not any(q[2]==d for q in QU):w=np.flatnonzero(g==99);QU.append((flat(z,w).astype('f2'),z['glo'][w][:,hi:hi+10]*5,d,r[w]))
    if MODE=='zev' and not TE:
        z=np.load(CT/TEST/f'{T}.npz');z=lkadd({k:z[k] for k in('tok','glo','tab','g','r','k')},TEST,T);g,r=z['g'],z['r'];hi=z['glo'].shape[1]-21;w=np.flatnonzero(((g==99)|(g>0))&(r<2)&keep(TEST,T,g,z['k']));TE.append((flat(z,w),z['glo'][w][:,hi:hi+10]*5,g[w],r[w]))
    if not nrm:scale()
    Y=np.concatenate(Y);U=np.concatenate(U);FD=np.concatenate(FD);mu,sd,kp=nrm['mu'],nrm['sd'],nrm['kp'];n0=sum(map(len,XG));XX=torch.empty((n0,int(kp.sum())),dtype=torch.float16,device=dv);a0=0
    while XG:v=XG.pop(0);XX[a0:a0+len(v)]=v;a0+=len(v);del v
    HH=torch.cat(HG);HG.clear();assert len(HH)==len(Y)==a0;t1=time.time();I=[np.flatnonzero(Y==c) for c in range(10)];assert min(map(len,I))>0
    # row lists per fold: rows made from a test row of fold k (zev: also those made from hold-out reals) are left out for the members that score fold k
    PA=np.concatenate(PA);TF=np.concatenate(TF);II=[]
    for k in range(FO):bad=((PA>=0)&((fold[np.maximum(PA,0)]==k)|((MODE=='zev')&(y[np.maximum(PA,0)]==0)))).any(1);II.append([np.flatnonzero((Y==c)&~bad) for c in range(10)]);II[-1]=[np.r_[q,np.repeat(q[TF[q]],TWW-1)] for q in II[-1]] if TWW>1 else II[-1]
    assert min(len(a) for q in II for a in q)>0;J=torch.zeros((FO,10,max(len(a) for q in II for a in q)),dtype=torch.long,device=dv);N=torch.tensor([[len(a) for a in q] for q in II],device=dv);kk=torch.arange(K,device=dv)%FO
    for k in range(FO):
        for c in range(10):J[k,c,:len(II[k][c])]=torch.tensor(II[k][c],device=dv)
    # members m with m % FO = k never see the test rows of fold k ; cumulative sampling weights of class 0 per fold
    CW=None if (FD<0).all() else [torch.tensor(np.cumsum(U[I[0]]*(FD[I[0]]!=k))/(U[I[0]]*(FD[I[0]]!=k)).sum(),device=dv,dtype=torch.float64) for k in range(FO)]
    g=torch.Generator(device=dv);g.manual_seed(SEED*100+int(T[1:]));torch.manual_seed(SEED*100+int(T[1:]));
    ed=None
    if PLE:
        # quantile edges of every input from 60,000 random training rows; equal edges become a step
        v=XX[torch.randperm(len(XX),generator=torch.Generator().manual_seed(SEED*100+int(T[1:])))[:60000].to(dv)].float().sort(0).values;e=v[torch.linspace(0,len(v)-1,PLE+1,device=dv).long()].T.contiguous();ed=(e[:,:-1],(e[:,1:]-e[:,:-1]).clamp(min=.01));del v
    net=Net(XX.shape[1],g,ed);W,B=net.P();sc=[net.sc] if SCL else [];ps=W+B+sc;opt=torch.optim.AdamW([dict(params=W,weight_decay=WD),dict(params=B,weight_decay=0.)]+([dict(params=sc,weight_decay=0.,mul=SCL)] if SCL else []),lr=torch.tensor(LR,device=dv),fused=True);ema=[p.detach().clone() for p in ps];cl=(torch.arange(BR,device=dv)%(10-NINE)+NINE);YY=cl.repeat(K);ls=0.
    for st in range(STEPS):
        uu=torch.rand(K,BR,device=dv,generator=g);q=(uu*N[kk][:,cl]).long()
        if CW is not None and not NINE:
            for k in range(FO):q[k::FO,0::10]=torch.searchsorted(CW[k],uu[k::FO,0::10].double().contiguous()).clamp(max=int(N[k,0])-1)
        ix=J[kk[:,None],cl[None].expand(K,-1),q];x=XX[ix].float();h=HH[ix]
        if MIX:lm=torch.rand(K,BR,1,device=dv)*.5+.5;x=lm*x+(1-lm)*x.roll(10-NINE,1);h=lm*h+(1-lm)*h.roll(10-NINE,1)
        if NOI:x=x+NOI*torch.randn_like(x)
        lr=LR*min(1,(st+1)/100)*(.5*(1+math.cos(math.pi*st/STEPS))*.98+.02)
        for G_ in opt.param_groups:G_['lr'].fill_(lr*G_.get('mul',1.))
        with torch.autocast('cuda',torch.bfloat16):o=net(x,h,True)
        L=Fn.cross_entropy(o.float().reshape(-1,10),YY)*K;opt.zero_grad(set_to_none=True);L.backward();opt.step();ls+=float(L.detach())/K if st>=STEPS-200 else 0
        if st>=STEPS//2:
            with torch.no_grad():torch._foreach_mul_(ema,.998);torch._foreach_add_(ema,[p.detach() for p in ps],alpha=.002)
        elif st%50==0:
            with torch.no_grad():torch._foreach_copy_(ema,[p.detach() for p in ps])
    with torch.no_grad():torch._foreach_copy_(ps,ema)
    if MODE!='zev':SM.net(dict(edges=None if ed is None else [q.cpu() for q in ed],weights=[p.detach().cpu() for p in ps],mu=mu,sd=sd,keep=kp,K=K,HID=HID,LAY=LAY,SCL=SCL,data=SPEC,steps=STEPS,seed=SEED),TAG,T)
    def pred(x,h,fo=None):
        # fo = fold per row: rows of fold k are predicted only by the members that did not see them
        o=[]
        with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
            for a in range(0,len(x),PB):v=torch.tensor(tr(x[a:a+PB]),device=dv).float()[None].expand(K,-1,-1);l=torch.log_softmax(net(v,torch.tensor(h[a:a+PB],device=dv).float()[None],False).float(),-1);w=torch.ones(K,l.shape[1],device=dv) if fo is None or not CLEAN else torch.stack([torch.tensor((fo[a:a+PB]<0)|(fo[a:a+PB]==m%FO),device=dv).float() for m in range(K)]);o.append((l*w[:,:,None]).sum(0)/w.sum(0)[:,None])
        L=torch.cat(o);return torch.log_softmax(L,-1).cpu().numpy()
    if MODE=='zev':
        x,h,g_,r=TE[0];L=pred(x,h);m=g_<99;Q=np.stack([L[(g_==99)&(r==q)] for q in(0,1)]);od=Path('scratch/donorlink/zev')/TAG;od.mkdir(parents=True,exist_ok=True);np.savez_compressed(od/f'{T}.npz',L=L[m].astype('f4'),g=g_[m],r=r[m],H=Q[:,y==0],P=np.exp(Q));p=Path('scratch/g6hunt/pred')/('zev_'+TAG);p.mkdir(exist_ok=True);np.savez_compressed(p/f'{T}.npz',P=np.exp(Q).astype('f'))
    else:
        fp=fold.copy()
        if FREE and NINE:fr=np.ones(len(fp),bool);fr[np.unique(np.concatenate([np.load(f"scratch/donorlink/augz{d.split('z')[-1]}.npz")[T+'_e'] for d in ND]))]=False;fp[fr]=-1
        P=np.concatenate([np.stack([np.exp(pred(x[r==q],h[r==q],fp)) for q in range(4)]) for x,h,_,r in QU]);p=Path('scratch/g6hunt/pred')/TAG;p.mkdir(exist_ok=True);np.savez_compressed(p/f'{T}.npz',P=P.astype('f'))
    print(T,'rows',len(Y),'smallest class',int(N.min()),'features',XX.shape[1],f'train loss {ls/200:.3f} {time.time()-t0:.0f}s (reading {t1-t0:.0f}s) {torch.cuda.max_memory_allocated()/1e9:.1f}GB',flush=True)
if MODE!='zev':SM.settings(TAG,data=SPEC,tables=TT,steps=STEPS,seeds='torch seed = 100 x SEED + table number (weights, batches, dropout); test-row folds default_rng([SEED, table number, 78])',SEED=SEED)
for T in TT:
    f=(Path('scratch/donorlink/zev')/TAG if MODE=='zev' else Path('scratch/g6hunt/pred')/TAG)/f'{T}.npz'
    if not f.exists():one(T)
