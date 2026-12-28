"""CTGAN (G8) and TVAE (G3), ctgan 0.13 defaults, in disjoint worlds (worlds.py): KC models per split and fold, trained at once with batched weights; virtual rare levels; rows outside the range of all real rows are rejected.
usage: REPOFF=.. ganz.py POOLSET kinds KC sizefactor seed rows_per_copy scored_rows_per_copy tables|all"""
import sys,time,os,warnings;warnings.filterwarnings('ignore');sys.path.insert(0,'.')
import numpy as np,pandas as pd
def main():
    import torch,torch.nn.functional as F
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path
    from src.data import read_table,TABLES
    from src.split import split
    from src.generate import encode,decode
    from scratch.donorlink import bgm
    from scratch.donorlink.vlev import sizes,apply as vapply,merge as vmerge,names as vnames
    from scratch.donorlink.worlds import size,sample,limits,allpos,ORDER
    dv='cuda';OUT,kinds,KC,frac,seed,nper,npool,tabs=sys.argv[1:9];KC=int(KC);K=8*KC;frac=float(frac);seed=int(seed);nper=int(nper);npool=int(npool);kinds=kinds.split(',');EP=300;B=int(os.environ.get('BSZ','500'));PAC=int(os.environ.get('PAC','10'));LRG,LRD=float(os.environ.get('LRG','2e-4')),float(os.environ.get('LRD','2e-4'));RNG=os.environ.get('RNG','own');MODE=os.environ.get('OOR','reject')
    TT=ORDER if tabs=='all' else tabs.split(',');GN=dict(tvae='g3',ctgan='g8')
    ex=ProcessPoolExecutor(int(os.environ.get('BGMW','5')));root=Path('scratch/donorlink/sim')
    def lin(i,o,fan):  # torch.nn.Linear default init with each model's true fan-in
        s=1/torch.sqrt(fan.float())[:,None,None];w=(torch.rand(K,i,o,device=dv)*2-1)*s;b=(torch.rand(K,1,o,device=dv)*2-1)*s;return [w.requires_grad_(),b.requires_grad_()]
    def ap(p,x):return torch.baddbmm(p[1],x,p[0])
    for T in TT:
        todo=[k for k in kinds if not (root/OUT/GN[k]/f'{T}.parquet').exists()]
        if not todo:continue
        (root/OUT/GN[todo[0]]).mkdir(parents=True,exist_ok=True)
        try:os.close(os.open(root/OUT/GN[todo[0]]/f'{T}.claim',os.O_CREAT|os.O_EXCL))
        except FileExistsError:continue
        t0=time.time();t=read_table(T);num,cat=list(t.num),list(t.cat);m=size(T,frac);R=allpos(T);Hs=[];codecs=[];VS={c:sizes(t.x[np.asarray(t.y)==0][c]) for c in cat};LO,HI=limits(T)
        for k in range(K):
            r=np.random.default_rng([seed,t.index,k]);h=t.x.iloc[sample(T,k//(2*KC),(k//KC)%2,m,[seed,t.index,k,1])].reset_index(drop=True);z,co=encode(h,num);z=z.copy()
            for c in cat:z[c]=vapply(z[c],VS[c],r)
            Hs.append(z);codecs.append(co)
        jobs=[(Hs[k][c].to_numpy(float),seed*1000+97*k+i) for k in range(K) for i,c in enumerate(num)];G=list(ex.map(bgm.fit,jobs,chunksize=4));dn=len(num);S=10
        cats=[sorted((set(t.x.iloc[R][c].astype(str))-({'L_RARE'} if len(VS[c]) else set()))|set(vnames(VS[c],m))) for c in cat];cs=[len(x) for x in cats];D=dn*(1+S)+sum(cs);C=sum(cs)
        X=np.zeros((K,m,D),'f');valid=np.zeros((K,D),bool);MU=np.zeros((K,dn,S));SD=np.ones((K,dn,S));code=np.zeros((K,m,max(len(cat),1)),int)
        for k in range(K):
            for i in range(dn):
                mu,sd,c,u=G[k*dn+i];o=i*(1+S);X[k,:,o]=u;X[k,np.arange(m),o+1+c]=1;valid[k,o]=True;valid[k,o+1:o+1+len(mu)]=True;MU[k,i,:len(mu)]=mu;SD[k,i,:len(mu)]=sd
            o=dn*(1+S)
            for j,c in enumerate(cat):
                v=pd.Index(cats[j]).get_indexer(Hs[k][c].astype(str));code[k,:,j]=v;X[k,np.arange(m),o+v]=1;valid[k,o+np.unique(v)]=True;o+=cs[j]
        # softmax groups padded to a common width
        gst=[i*(1+S)+1 for i in range(dn)]+list(dn*(1+S)+np.cumsum([0]+cs[:-1])) if cat else [i*(1+S)+1 for i in range(dn)];gsz=[S]*dn+cs;W=max(gsz);ix=np.zeros((len(gst),W),int);gm=np.zeros((len(gst),W),bool)
        for q,(a,w) in enumerate(zip(gst,gsz)):ix[q,:w]=np.arange(a,a+w);gm[q,:w]=True
        ixt=torch.tensor(ix,device=dv);gmt=torch.tensor(gm,device=dv);fl=torch.tensor(ix[gm],device=dv);val=torch.tensor(valid,device=dv);gv=val[:,ixt]&gmt[None];tan=torch.tensor(np.arange(dn)*(1+S),device=dv);Xt=torch.tensor(X,device=dv);vf=val.float()
        def rng_k(k):
            # range of all real rows in the units of model k's codec
            z=np.vstack([LO,HI])
            for i,c in enumerate(num):
                if c in codecs[k]:st,og=codecs[k][c];z[:,i]=np.rint((z[:,i]-og)/st)
            return z
        ni=val.sum(1);nc=val[:,dn*(1+S):].sum(1) if C else torch.zeros(K,device=dv,dtype=torch.long);E=128;ko=torch.arange(K,device=dv)[:,None]
        def grp(x):return x[:,:,ixt].masked_fill(~gv[:,None],-1e9)  # K,B,G,W
        def inv(fake,comp,catc,sig=None):
            # fake: K,n,dn normalised values; comp K,n,dn ; catc K,n,ncat
            u=fake if sig is None else fake+torch.randn_like(fake)*sig[:,None];u=u.clamp(-1,1).double().cpu().numpy();comp=comp.cpu().numpy();catc=catc.cpu().numpy();o=[];acc=[]
            for k in range(K):
                v=u[k]*4*SD[k][np.arange(dn),comp[k]]+MU[k][np.arange(dn),comp[k]]
                for i,c in enumerate(num):
                    if c in codecs[k]:v[:,i]=np.rint(v[:,i])
                h=rng_k(k);ok=((v>=h.min(0))&(v<=h.max(0))).all(1) if dn else np.ones(len(v),bool)
                if MODE=='clip' and dn:v=np.clip(v,h.min(0),h.max(0));ok=np.ones(len(v),bool)
                acc.append(ok.mean());o.append((v[ok],catc[k][ok]))
            return o,acc
        def finish(kind,draw):
            keep=[[] for _ in range(K)];have=np.zeros(K,int);A=[]
            for it in range(60):
                o,acc=draw();A.append(acc)
                for k in range(K):keep[k].append(o[k]);have[k]+=len(o[k][0])
                if have.min()>=nper:break
            fr=[]
            for k in range(K):
                v=np.concatenate([a for a,_ in keep[k]])[:nper];cc=np.concatenate([b for _,b in keep[k]])[:nper];g=pd.DataFrame(v,columns=num)
                for j,c in enumerate(cat):g[c]=np.asarray(cats[j],dtype=object)[cc[:,j]]
                s=decode(g,codecs[k],num)
                for c in cat:s[c]=vmerge(s[c])
                s=s[list(t.x.columns)];s['__k']=k;s['__r']=k//(2*KC);s['__c']=(k//KC)%2;s['__p']=(np.arange(len(s))<npool).astype(int);fr.append(s)
            d=root/OUT/GN[kind];d.mkdir(parents=True,exist_ok=True);pd.concat(fr,ignore_index=True).to_parquet(d/f'{T}.parquet');print(OUT,kind,T,'H',m,'K',K,'accept',np.round(np.mean(A,0),2).tolist(),'rows',int(np.minimum(have,nper).sum()),f'{time.time()-t0:.0f}s',flush=True)
        torch.manual_seed(seed*100+t.index);tb=time.time()-t0
        if 'ctgan' in todo:
            g1=E+nc;P1=lin(E+C,256,g1);b1=[torch.ones(K,1,256,device=dv,requires_grad=True),torch.zeros(K,1,256,device=dv,requires_grad=True)];P2=lin(E+C+256,256,g1+256);b2=[torch.ones(K,1,256,device=dv,requires_grad=True),torch.zeros(K,1,256,device=dv,requires_grad=True)];P3=lin(E+C+512,D,g1+512)
            d1=lin((D+C)*PAC,256,(ni+nc)*PAC);d2=lin(256,256,torch.full((K,),256,device=dv));d3=lin(256,1,torch.full((K,),256,device=dv));pg=P1+b1+P2+b2+P3;pd_=d1+d2+d3
            oG=torch.optim.Adam(pg,lr=LRG,betas=(.5,.9),weight_decay=1e-6,fused=True);oD=torch.optim.Adam(pd_,lr=LRD,betas=(.5,.9),weight_decay=1e-6,fused=True)
            def bn(x,b):return (x-x.mean(1,keepdim=True))/torch.sqrt(x.var(1,unbiased=False,keepdim=True)+1e-5)*b[0]+b[1]
            def gen(z):
                h=torch.cat([F.relu(bn(ap(P1,z),b1)),z],2);h=torch.cat([F.relu(bn(ap(P2,h),b2)),h],2);return ap(P3,h)
            def act(x):
                l=grp(x);e=-torch.log(torch.empty_like(l).exponential_().clamp_min(1e-20));p=torch.softmax((l+e)/.2,-1);o=torch.zeros_like(x);o=o.index_copy(2,fl,p.flatten(2)[:,:,gmt.flatten()]);return o.index_copy(2,tan,torch.tanh(x[:,:,tan]))*vf[:,None]
            def dis(x):
                x=x.reshape(K,-1,PAC*(D+C));h=F.dropout(F.leaky_relu(ap(d1,x),.2),.5);h=F.dropout(F.leaky_relu(ap(d2,h),.2),.5);return ap(d3,h)
            if C:
                cst=np.r_[0,np.cumsum(cs[:-1])].astype(int);cnt=np.zeros((K,len(cat),max(cs)));order=np.zeros((K,len(cat),m),int);start=np.zeros((K,len(cat),max(cs)),int)
                for k in range(K):
                    for j in range(len(cat)):cnt[k,j]=np.bincount(code[k,:,j],minlength=max(cs));order[k,j]=np.argsort(code[k,:,j],kind='stable');start[k,j]=np.r_[0,np.cumsum(cnt[k,j])[:-1]]
                pr=np.log(cnt+1);pr/=pr.sum(2,keepdims=True);cdf=torch.tensor(pr.cumsum(2),device=dv,dtype=torch.float);cntt=torch.tensor(cnt,device=dv,dtype=torch.float);ordt=torch.tensor(order,device=dv);stt=torch.tensor(start,device=dv);cstt=torch.tensor(cst,device=dv);nc_=len(cat);flatp=torch.tensor(pr.reshape(K,-1),device=dv,dtype=torch.float)
                def cond(n):
                    j=torch.randint(0,nc_,(K,n),device=dv);u=torch.rand(K,n,1,device=dv);o=(cdf[ko,j]>u).float().argmax(2);c=torch.zeros(K,n,C,device=dv).scatter_(2,(cstt[j]+o)[:,:,None],1.);return c,j,o
            def real(j=None,o=None):
                if j is None:i=torch.randint(0,m,(K,B),device=dv)
                else:i=ordt[ko,j,stt[ko,j,o]+(torch.rand(K,B,device=dv)*cntt[ko,j,o]).long().clamp(max=m-1)]
                return Xt[ko,i]
            steps=EP*max(m//B,1)
            for it in range(steps):
                z=torch.randn(K,B,E,device=dv)
                if C:
                    c1,j,o=cond(B);pm=torch.rand(K,B,device=dv).argsort(1);rc=torch.cat([real(j[ko,pm],o[ko,pm]),c1[ko,pm]],2)
                    with torch.no_grad():fc=torch.cat([act(gen(torch.cat([z,c1],2))),c1],2)
                else:
                    rc=real()
                    with torch.no_grad():fc=act(gen(z))
                a=torch.rand(K,B//PAC,1,1,device=dv).expand(-1,-1,PAC,D+C).reshape(K,B,D+C);xi=(a*rc+(1-a)*fc).requires_grad_();gi=torch.autograd.grad(dis(xi).sum(),xi,create_graph=True)[0].reshape(K,B//PAC,-1);pen=(((gi**2).sum(2)+1e-12).sqrt()-1).pow(2).mean(1)*10
                ld=(dis(fc).mean((1,2))-dis(rc).mean((1,2))+pen).sum();oD.zero_grad();ld.backward();oD.step()
                z=torch.randn(K,B,E,device=dv)
                if C:
                    c1,j,o=cond(B);f=gen(torch.cat([z,c1],2));y=dis(torch.cat([act(f),c1],2));lp=torch.log_softmax(grp(f)[:,:,dn:],-1);ce=-lp.gather(2,j[:,:,None,None].expand(-1,-1,1,W))[:,:,0].gather(2,o[:,:,None])[:,:,0].mean(1)
                else:f=gen(z);y=dis(act(f));ce=0.
                lg=(-y.mean((1,2))+ce).sum();oG.zero_grad();lg.backward();oG.step()
            def draw():
                U,CP,CC=[],[],[]
                with torch.no_grad():
                    for _ in range(4):
                        z=torch.randn(K,B,E,device=dv)
                        if C:q=torch.multinomial(flatp,B,replacement=True);jj=q//max(cs);oo=q%max(cs);z=torch.cat([z,torch.zeros(K,B,C,device=dv).scatter_(2,(cstt[jj]+oo)[:,:,None],1.)],2)
                        x=gen(z);l=grp(x);e=-torch.log(torch.empty_like(l).exponential_().clamp_min(1e-20));w=(l+e).argmax(-1);U.append(torch.tanh(x[:,:,tan]));CP.append(w[:,:,:dn]);CC.append(w[:,:,dn:])
                return inv(torch.cat(U,1),torch.cat(CP,1),torch.cat(CC,1))
            finish('ctgan',draw)
        if 'tvae' in todo:
            f0=lambda v:torch.full((K,),v,device=dv);e1=lin(D,128,ni);e2=lin(128,128,f0(128));mu_=lin(128,E,f0(128));lv_=lin(128,E,f0(128));q1=lin(E,128,f0(128));q2=lin(128,128,f0(128));q3=lin(128,D,f0(128));sg=torch.full((K,D),.1,device=dv,requires_grad=True)
            opt=torch.optim.Adam(e1+e2+mu_+lv_+q1+q2+q3+[sg],lr=1e-3,weight_decay=1e-5,fused=True);dec=lambda z:ap(q3,F.relu(ap(q2,F.relu(ap(q1,z)))));tgt=grp(Xt).argmax(-1)
            for ep in range(EP):
                pm=torch.rand(K,m,device=dv).argsort(1)
                for a in range(0,m,B):
                    i=pm[:,a:a+B];x=Xt[ko,i];b=x.shape[1];h=F.relu(ap(e2,F.relu(ap(e1,x))));mu=ap(mu_,h);lv=ap(lv_,h);y=dec(mu+torch.randn_like(mu)*torch.exp(.5*lv));s=sg[:,tan]
                    ln=(((x[:,:,tan]-torch.tanh(y[:,:,tan]))**2/2/(s[:,None]**2)).sum((1,2))+(torch.log(s)*b).sum(1)) if dn else 0.
                    ce=-torch.log_softmax(grp(y),-1).gather(3,tgt[ko,i][...,None]).sum((1,2,3));kl=-.5*(1+lv-mu**2-lv.exp()).sum((1,2));loss=((ln+ce)*2/b+kl/b).sum();opt.zero_grad();loss.backward();opt.step()
                    with torch.no_grad():sg.clamp_(.01,1.)
            def draw():
                with torch.no_grad():y=dec(torch.randn(K,2000,E,device=dv));w=grp(y).argmax(-1);return inv(torch.tanh(y[:,:,tan]),w[:,:,:dn],w[:,:,dn:],sg[:,tan])
            finish('tvae',draw)
    ex.shutdown()
if __name__=='__main__':main()
