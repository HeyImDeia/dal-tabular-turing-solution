"""CTGAN (G8) under other settings, trained like in ganz.py (disjoint worlds, batched weights), to see which one looks like the labelled rows. Data and mixture fits are prepared once per table.
usage: REPOFF=.. AUG=.. ganset.py "name:k=v,k=v;name:..." KC seed rows_per_copy tables -> sim/gset/<name>/<T>.parquet
keys: ep epochs, b batch, pac, lr, ds discriminator steps, g / d hidden width of generator / discriminator, e noise size, logf 1/0 log frequencies, mf 1 = rare levels merged before training, wd weight decay, steps fixed number of steps, rule floor/ceil/round, cap = largest number of steps, samp log/orig = category frequencies of the condition at sampling, do dropout, sd = 1, 2, .. further independent runs of a setting on the same training samples"""
import sys,time,os,warnings,pickle;warnings.filterwarnings('ignore');sys.path.insert(0,'.')
import numpy as np,pandas as pd
def main():
    import torch,torch.nn.functional as F
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path
    from src.data import read_table
    from src.generate import encode,decode
    from scratch.donorlink import bgm
    from scratch.donorlink.vlev import sizes,apply as vapply,merge as vmerge,names as vnames
    from scratch.donorlink.worlds import size,sample,limits,allpos
    dv='cuda';SET=[(a.partition(':')[0],dict(p.split('=') for p in a.partition(':')[2].split(',') if p)) for a in sys.argv[1].split(';')];KC,seed,nper=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]);TT=sys.argv[5].split(',');K=8*KC
    ex=ProcessPoolExecutor(int(os.environ.get('BGMW','5')));root=Path('scratch/donorlink/sim/gset')
    def lin(i,o,fan):
        s=1/torch.sqrt(fan.float())[:,None,None];w=(torch.rand(K,i,o,device=dv)*2-1)*s;b=(torch.rand(K,1,o,device=dv)*2-1)*s;return [w.requires_grad_(),b.requires_grad_()]
    def ap(p,x):return torch.baddbmm(p[1],x,p[0])
    for T in TT:
      for mf in (0,1):
        todo=[(n,c) for n,c in SET if int(c.get('mf',0))==mf and not (root/n/f'{T}.parquet').exists()]
        if not todo:continue
        t0=time.time();t=read_table(T);num,cat=list(t.num),list(t.cat);m=size(T,float(os.environ.get('FRAC','1')));R=allpos(T);Hs=[];codecs=[];VS={c:([] if mf else sizes(t.x[np.asarray(t.y)==0][c])) for c in cat};LO,HI=limits(T)
        for k in range(K):
            r=np.random.default_rng([seed,t.index,k]);h=t.x.iloc[sample(T,k//(2*KC),(k//KC)%2,m,[seed,t.index,k,1])].reset_index(drop=True);z,co=encode(h,num);z=z.copy()
            for c in cat:
                if len(VS[c]):z[c]=vapply(z[c],VS[c],r)
            Hs.append(z);codecs.append(co)
        fc_=Path(f'scratch/donorlink/sim/gset/bgm_{T}_{K}_{seed}_{m}_{os.environ.get("REPOFF","0")}.pkl');fc_.parent.mkdir(parents=True,exist_ok=True)
        if fc_.exists():G=pickle.load(open(fc_,'rb'))
        else:
            jobs=[(Hs[k][c].to_numpy(float),seed*1000+97*k+i) for k in range(K) for i,c in enumerate(num)];G=list(ex.map(bgm.fit,jobs,chunksize=4));pickle.dump(G,open(fc_,'wb'))
        dn=len(num);S=10;cats=[sorted((set(t.x.iloc[R][c].astype(str))-({'L_RARE'} if len(VS[c]) else set()))|set(vnames(VS[c],m) if len(VS[c]) else [])) for c in cat];cs=[len(x) for x in cats];D=dn*(1+S)+sum(cs);C=sum(cs)
        X=np.zeros((K,m,D),'f');valid=np.zeros((K,D),bool);MU=np.zeros((K,dn,S));SD=np.ones((K,dn,S));code=np.zeros((K,m,max(len(cat),1)),int)
        for k in range(K):
            for i in range(dn):mu,sd,c,u=G[k*dn+i];o=i*(1+S);X[k,:,o]=u;X[k,np.arange(m),o+1+c]=1;valid[k,o]=True;valid[k,o+1:o+1+len(mu)]=True;MU[k,i,:len(mu)]=mu;SD[k,i,:len(mu)]=sd
            o=dn*(1+S)
            for j,c in enumerate(cat):v=pd.Index(cats[j]).get_indexer(Hs[k][c].astype(str));code[k,:,j]=v;X[k,np.arange(m),o+v]=1;valid[k,o+np.unique(v)]=True;o+=cs[j]
        gst=[i*(1+S)+1 for i in range(dn)]+list(dn*(1+S)+np.cumsum([0]+cs[:-1])) if cat else [i*(1+S)+1 for i in range(dn)];gsz=[S]*dn+cs;W=max(gsz);ix=np.zeros((len(gst),W),int);gm=np.zeros((len(gst),W),bool)
        for q,(a,w) in enumerate(zip(gst,gsz)):ix[q,:w]=np.arange(a,a+w);gm[q,:w]=True
        ixt=torch.tensor(ix,device=dv);gmt=torch.tensor(gm,device=dv);fl=torch.tensor(ix[gm],device=dv);val=torch.tensor(valid,device=dv);gv=val[:,ixt]&gmt[None];tan=torch.tensor(np.arange(dn)*(1+S),device=dv);Xt=torch.tensor(X,device=dv);vf=val.float();ni=val.sum(1);nc=val[:,dn*(1+S):].sum(1) if C else torch.zeros(K,device=dv,dtype=torch.long);ko=torch.arange(K,device=dv)[:,None]
        def rng_k(k):
            z=np.vstack([LO,HI])
            for i,c in enumerate(num):
                if c in codecs[k]:st,og=codecs[k][c];z[:,i]=np.rint((z[:,i]-og)/st)
            return z
        def grp(x):return x[:,:,ixt].masked_fill(~gv[:,None],-1e9)
        if C:
            cst=np.r_[0,np.cumsum(cs[:-1])].astype(int);cnt=np.zeros((K,len(cat),max(cs)));order=np.zeros((K,len(cat),m),int);start=np.zeros((K,len(cat),max(cs)),int)
            for k in range(K):
                for j in range(len(cat)):cnt[k,j]=np.bincount(code[k,:,j],minlength=max(cs));order[k,j]=np.argsort(code[k,:,j],kind='stable');start[k,j]=np.r_[0,np.cumsum(cnt[k,j])[:-1]]
            cntt=torch.tensor(cnt,device=dv,dtype=torch.float);ordt=torch.tensor(order,device=dv);stt=torch.tensor(start,device=dv);cstt=torch.tensor(cst,device=dv);nc_=len(cat)
        for name,cf in todo:
            f_=lambda k,d:float(cf.get(k,d));EP,B,PAC,LR,DS,GW,DW,E,DO=int(f_('ep',300)),int(f_('b',500)),int(f_('pac',10)),f_('lr',2e-4),int(f_('ds',1)),int(f_('g',256)),int(f_('d',256)),int(f_('e',128)),f_('do',.5);wd=f_('wd',1e-6);rule=cf.get('rule','floor');sp=dict(floor=m//B,ceil=-(-m//B),round=int(np.rint(m/B)))[rule];steps=min(int(f_('steps',EP*max(sp,1))),int(f_('cap',10**9)));torch.manual_seed((seed+7919*int(f_('sd',0)))*100+t.index);tb=time.time()
            if C:
                pr=np.log(cnt+1) if int(f_('logf',1)) else cnt.copy();pr/=pr.sum(2,keepdims=True);cdf=torch.tensor(pr.cumsum(2),device=dv,dtype=torch.float);ps=pr if cf.get('samp','log')=='log' else cnt/cnt.sum(2,keepdims=True);flatp=torch.tensor(ps.reshape(K,-1),device=dv,dtype=torch.float)
                def cond(n):
                    j=torch.randint(0,nc_,(K,n),device=dv);u=torch.rand(K,n,1,device=dv);o=(cdf[ko,j]>u).float().argmax(2);c=torch.zeros(K,n,C,device=dv).scatter_(2,(cstt[j]+o)[:,:,None],1.);return c,j,o
            g1=E+nc;P1=lin(E+C,GW,g1);b1=[torch.ones(K,1,GW,device=dv,requires_grad=True),torch.zeros(K,1,GW,device=dv,requires_grad=True)];P2=lin(E+C+GW,GW,g1+GW);b2=[torch.ones(K,1,GW,device=dv,requires_grad=True),torch.zeros(K,1,GW,device=dv,requires_grad=True)];P3=lin(E+C+2*GW,D,g1+2*GW)
            d1=lin((D+C)*PAC,DW,(ni+nc)*PAC);d2=lin(DW,DW,torch.full((K,),DW,device=dv));d3=lin(DW,1,torch.full((K,),DW,device=dv));pg=P1+b1+P2+b2+P3;pd_=d1+d2+d3
            oG=torch.optim.Adam(pg,lr=LR,betas=(.5,.9),weight_decay=wd,fused=True);oD=torch.optim.Adam(pd_,lr=LR,betas=(.5,.9),weight_decay=wd,fused=True)
            def bn(x,b):return (x-x.mean(1,keepdim=True))/torch.sqrt(x.var(1,unbiased=False,keepdim=True)+1e-5)*b[0]+b[1]
            def gen(z):h=torch.cat([F.relu(bn(ap(P1,z),b1)),z],2);h=torch.cat([F.relu(bn(ap(P2,h),b2)),h],2);return ap(P3,h)
            def act(x):
                l=grp(x);e=-torch.log(torch.empty_like(l).exponential_().clamp_min(1e-20));p=torch.softmax((l+e)/.2,-1);o=torch.zeros_like(x);o=o.index_copy(2,fl,p.flatten(2)[:,:,gmt.flatten()]);return o.index_copy(2,tan,torch.tanh(x[:,:,tan]))*vf[:,None]
            def dis(x):x=x.reshape(K,-1,PAC*(D+C));h=F.dropout(F.leaky_relu(ap(d1,x),.2),DO);h=F.dropout(F.leaky_relu(ap(d2,h),.2),DO);return ap(d3,h)
            def real(j=None,o=None):
                i=torch.randint(0,m,(K,B),device=dv) if j is None else ordt[ko,j,stt[ko,j,o]+(torch.rand(K,B,device=dv)*cntt[ko,j,o]).long().clamp(max=m-1)];return Xt[ko,i]
            for it in range(steps):
                for _ in range(DS):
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
                if C:c1,j,o=cond(B);f=gen(torch.cat([z,c1],2));y=dis(torch.cat([act(f),c1],2));lp=torch.log_softmax(grp(f)[:,:,dn:],-1);ce=-lp.gather(2,j[:,:,None,None].expand(-1,-1,1,W))[:,:,0].gather(2,o[:,:,None])[:,:,0].mean(1)
                else:f=gen(z);y=dis(act(f));ce=0.
                lg=(-y.mean((1,2))+ce).sum();oG.zero_grad();lg.backward();oG.step()
            keep=[[] for _ in range(K)];have=np.zeros(K,int);A=[]
            for it in range(60):
                U,CP,CC=[],[],[]
                with torch.no_grad():
                    for _ in range(max(1,int(np.ceil(800/B)))):
                        z=torch.randn(K,B,E,device=dv)
                        if C:q=torch.multinomial(flatp,B,replacement=True);jj=q//max(cs);oo=q%max(cs);z=torch.cat([z,torch.zeros(K,B,C,device=dv).scatter_(2,(cstt[jj]+oo)[:,:,None],1.)],2)
                        x=gen(z);l=grp(x);e=-torch.log(torch.empty_like(l).exponential_().clamp_min(1e-20));w=(l+e).argmax(-1);U.append(torch.tanh(x[:,:,tan]));CP.append(w[:,:,:dn]);CC.append(w[:,:,dn:])
                u=torch.cat(U,1).clamp(-1,1).double().cpu().numpy();comp=torch.cat(CP,1).cpu().numpy();catc=torch.cat(CC,1).cpu().numpy()
                for k in range(K):
                    v=u[k]*4*SD[k][np.arange(dn),comp[k]]+MU[k][np.arange(dn),comp[k]]
                    for i,c in enumerate(num):
                        if c in codecs[k]:v[:,i]=np.rint(v[:,i])
                    h=rng_k(k);ok=((v>=h.min(0))&(v<=h.max(0))).all(1);A.append(ok.mean());keep[k].append((v[ok],catc[k][ok]));have[k]+=ok.sum()
                if have.min()>=nper:break
            fr=[]
            for k in range(K):
                v=np.concatenate([a for a,_ in keep[k]])[:nper];cc=np.concatenate([b for _,b in keep[k]])[:nper];g=pd.DataFrame(v,columns=num)
                for j,c in enumerate(cat):g[c]=np.asarray(cats[j],dtype=object)[cc[:,j]]
                s=decode(g,codecs[k],num)
                if not mf:
                    for c in cat:s[c]=vmerge(s[c])
                s=s[list(t.x.columns)];s['__k']=k;s['__r']=k//(2*KC);s['__c']=(k//KC)%2;fr.append(s)
            (root/name).mkdir(parents=True,exist_ok=True);pd.concat(fr,ignore_index=True).to_parquet(root/name/f'{T}.parquet');print(T,name,cf,'H',m,'K',K,'steps',steps,'accept %.2f'%np.mean(A),f'{time.time()-tb:.0f}s (data {tb-t0:.0f}s) gpu {torch.cuda.max_memory_reserved()/1e9:.1f}GB',flush=True)
            del P1,P2,P3,d1,d2,d3,oG,oD;torch.cuda.empty_cache()
    ex.shutdown()
if __name__=='__main__':main()
