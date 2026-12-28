"""Diffusion evidence for G6 (TabDDPM): per row denoising losses and a variational bound of log p(row) under TabDDPM models (best-fitting settings: Gaussian diffusion of quantile-normal numerics and one-hot categories, more than 10 levels as codes, T=100, 2 x 256) trained on the context rows of augctx.prep (half A + one fold of confidently real test rows). No row is scored by a model that saw it.
All 4 half splits x 2 folds x CP copies of one table are trained together. Output per split: k = columns NAMES, ok, sz (kde1.py layout).
usage: dd6.py OUT tables|all [shard/n] ; env CP copies (2), STEPS (2000), POOLS as in augctx"""
import sys,os,time,math,numpy as np,torch
from pathlib import Path
from sklearn.preprocessing import QuantileTransformer
from scratch.donorlink.fastddpm import Net,betas
from scratch.donorlink.augctx import prep
from scratch.donorlink.smv import hs
torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high');dv='cuda';OUTD=Path('scratch/donorlink/dens');CP=int(os.environ.get('CP','2'));STEPS=int(os.environ.get('STEPS','2000'));T=100;TG=[0,1,2,4,7,12,20,32,50,75];NS=8
NAMES=['dd_elbo','dd_num','dd_cat','dd_lo','dd_mid','dd_hi','dd_max','dd_sd','dd_x0n','dd_x0c']
def one(n,OUT):
    fs=[OUTD/OUT/f'{n}_{r}.npz' for r in range(4)]
    if all(f.exists() for f in fs):return
    t0=time.time();PR=[prep(n,r) for r in range(4)];t=PR[0]['t'];isc=PR[0]['isc'];d=len(isc);nu=[j for j in range(d) if not isc[j]];ca=[j for j in range(d) if isc[j]];CX=[]
    lev=[int(max(p['M'][:,j].max() for p in PR))+1 for j in ca];D=len(nu)+sum(lev);own=np.r_[np.arange(len(nu)),np.repeat(np.arange(len(ca)),lev)+len(nu)] if ca else np.arange(len(nu))
    for p in PR:
        for c in(0,1):CX.append((p,c,np.r_[np.arange(p['nA']),p['E'][p['Ef']==c]]))
    m=min(min(len(x[2]) for x in CX),int(1.15*hs(t)));rng=np.random.default_rng([t.index,61]);K=len(CX)*CP;QT,Z=[],[]
    def enc(qt,M):
        A=[qt.transform(M[:,nu])] if nu else []
        for j,l in zip(ca,lev):A.append(np.eye(l)[M[:,j].astype(int)])
        return np.hstack(A).astype('f4')
    for k in range(K):
        p,c,ix=CX[k//CP];x=p['M'][np.sort(rng.choice(ix,m,replace=False))];qt=QuantileTransformer(n_quantiles=max(min(m//30,1000),10),output_distribution='normal',subsample=10**9,random_state=0).fit(x[:,nu]) if nu else None;QT.append(qt);Z.append(enc(qt,x))
    Z=torch.tensor(np.stack(Z),device=dv);g=torch.Generator(device=dv);g.manual_seed(100+t.index);b=betas('cosine',T);al=1-b;ac=np.cumprod(al);f=lambda v:torch.tensor(v,dtype=torch.float32,device=dv);SA,S1=f(np.sqrt(ac)),f(np.sqrt(1-ac));net=Net(K,D,256,2,128,g);P=net.params();lr=1e-3;opt=torch.optim.AdamW(P,lr=torch.tensor(lr,device=dv),weight_decay=1e-4,fused=True);bs=min(1024,m);ka=torch.arange(K,device=dv)[:,None]
    for i in range(STEPS):
        ix=torch.randint(0,m,(K,bs),device=dv,generator=g);x0=Z[ka,ix];tt=torch.randint(0,T,(K,bs),device=dv,generator=g);e=torch.randn(x0.shape,device=dv,generator=g);out=net(SA[tt][...,None]*x0+S1[tt][...,None]*e,tt,True);loss=((out-e)**2).mean((1,2)).sum();opt.zero_grad(set_to_none=True);loss.backward();opt.step();opt.param_groups[0]['lr'].fill_(lr*(1-(i+1)/STEPS))
    t1=time.time();wt=b/(2*al*(1-ac));ed=np.r_[0,(np.array(TG[1:])+np.array(TG[:-1])+1)//2,T];W=[wt[ed[i]:ed[i+1]].sum() for i in range(len(TG))];ow=torch.tensor(own,device=dv);G=len(nu)+len(ca)
    R=[np.zeros((len(p['M']),len(NAMES)),'f') for p in PR]
    with torch.no_grad():
        E0=torch.randn(len(TG),NS//2,D,device=dv,generator=g);E0=torch.cat([E0,-E0],1)
        for u,(p,c,_) in enumerate(CX):
            q=np.flatnonzero(p['ok']&(p['fold']==c));A=[]
            for z in range(CP):
                k=u*CP+z;X=torch.tensor(enc(QT[k],p['M'][q]),device=dv);sub=Net.__new__(Net);sub.__dict__.update(net.__dict__)
                class Bk:
                    def __init__(s,l):s.W,s.b=l.W[k:k+1],l.b[k:k+1]
                    def __call__(s,x):return torch.baddbmm(s.b,x,s.W)
                for a in('proj','t1','t2','out'):setattr(sub,a,Bk(getattr(net,a)))
                sub.L=[Bk(l) for l in net.L];o=[]
                for a in range(0,len(X),2000):
                    x=X[a:a+2000];l=torch.zeros(len(TG),len(x),G,device=dv);x0e=torch.zeros(len(TG),len(x),G,device=dv)
                    for i,tv in enumerate(TG):
                        for s in range(NS):
                            e=E0[i,s][None];h=sub((SA[tv]*x+S1[tv]*e)[None],torch.full((1,len(x)),tv,device=dv))[0];l[i].index_add_(1,ow,(h-e)**2/NS)
                    o.append(l)
                A.append(torch.cat(o,1))
            L=torch.stack(A).mean(0);SDk=torch.stack(A).sum(-1).std(0,unbiased=False) if CP>1 else L.sum(-1)*0;w=torch.tensor(W,device=dv,dtype=torch.float32)[:,None,None];V=(w*L).sum(0);nn_=len(nu);sm=L.sum(-1)
            F=torch.stack([V.sum(1),V[:,:nn_].sum(1),V[:,nn_:].sum(1),sm[:3].mean(0),sm[3:7].mean(0),sm[7:].mean(0),V.max(1).values,(w[:,:,0]*SDk).sum(0),L[:4,:,:nn_].mean(0).max(1).values if nn_ else V.sum(1)*0,L[3:7,:,nn_:].mean(0).max(1).values if ca else V.sum(1)*0],1);R[u//2][q]=F.cpu().numpy()
    for r,p in enumerate(PR):fs[r].parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(fs[r],sz=p['sz'][1:]-p['nA'],ok=p['ok'][p['nA']:],k=np.log(R[r][p['nA']:]+1e-3))
    print(n,'columns',d,'dims',D,'context',m,f'train loss {float(loss)/K:.3f} train {t1-t0:.0f}s total {time.time()-t0:.0f}s {torch.cuda.max_memory_allocated()/1e9:.1f}GB',flush=True)
if __name__=='__main__':
    from src.data import TABLES,read_table
    OUT,tb=sys.argv[1:3];TT=list(TABLES) if tb=='all' else tb.split(',');i0,k=map(int,(sys.argv[3] if len(sys.argv)>3 else '0/1').split('/'))
    for n in sorted(TT,key=lambda n:-read_table(n).x.size)[i0::k]:one(n,OUT)
