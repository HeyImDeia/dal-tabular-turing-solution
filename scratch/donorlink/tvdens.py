"""TVAE (G3 family) log density of rows by importance sampling through the encoder. Per table: 4 half splits x K models trained on half A (ctgan TVAE defaults, 300 epochs), evaluated on the same row lists as dens.py.
usage: tvdens.py OUT shard/n [K] -> dens/OUT/<T>_<rep>.npz with one column per array"""
import sys,time,os,warnings;warnings.filterwarnings('ignore');sys.path.insert(0,'.')
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
def main():
    import torch,torch.nn.functional as F
    from pathlib import Path
    from src.data import read_table,TABLES
    from src.split import split
    from src.generate import encode
    from scratch.donorlink import bgm
    from scratch.donorlink.pools import frame
    from scratch.donorlink.half2 import halves_of,OUT as HALF
    dv='cuda';OUT,sh=sys.argv[1:3];J=int(sys.argv[3]) if len(sys.argv)>3 else 3;REP=4;K=J*REP;SHARP=tuple(map(float,os.environ.get('SHARP','1,2,4').split(',')));NIT=int(os.environ.get('NIT','8'));INF=float(os.environ.get('INF','1'));EP=300;B=500;E=128;S=10;i0,nk=map(int,sh.split('/'));od=Path('scratch/donorlink/dens')/OUT;od.mkdir(parents=True,exist_ok=True);ex=ProcessPoolExecutor(4)
    def lin(i,o,fan):
        s=1/torch.sqrt(fan.float())[:,None,None];return [((torch.rand(K,i,o,device=dv)*2-1)*s).requires_grad_(),((torch.rand(K,1,o,device=dv)*2-1)*s).requires_grad_()]
    ap=lambda p,x:torch.baddbmm(p[1],x,p[0])
    TL=os.environ['TABS'].split(',') if os.environ.get('TABS') else sorted(TABLES,key=lambda n:-read_table(n).x.size)[i0::nk]
    for T in TL:
        if (od/f'{T}_{REP-1}.npz').exists():continue
        t0=time.time();t=read_table(T);s_=split(t);cols=list(t.x.columns);num,cat=list(t.num),list(t.cat);ref=t.x.iloc[np.sort(s_.ref)][cols].reset_index(drop=True);dn=len(num);AI=[halves_of(T,r,len(ref))[0] for r in range(REP)];m=min(len(a) for a in AI);R=[ref.iloc[a[:m]] for a in AI];Rz=[encode(x,num)[0] for x in R];cod=[encode(x,num)[1] for x in R]
        fits=list(ex.map(bgm.fit,[(Rz[r][c].to_numpy(float),97*r+i) for r in range(REP) for i,c in enumerate(num)],chunksize=4));cats=[sorted(set(t.x[c].astype(str))) for c in cat];cs=[len(x) for x in cats];D=dn*(1+S)+sum(cs)
        MU=np.zeros((REP,dn,S));SD=np.ones((REP,dn,S));LW=np.full((REP,dn,S),-1e9);val=np.zeros((REP,D),bool)
        for r in range(REP):
            for i in range(dn):mu,sd,c,u=fits[r*dn+i];q=len(mu);MU[r,i,:q]=mu;SD[r,i,:q]=sd;LW[r,i,:q]=np.log(np.bincount(c,minlength=q)/len(c)+1e-6);o=i*(1+S);val[r,o]=True;val[r,o+1:o+1+q]=True
        def tf(x,r,sample=None):
            """rows -> transformed matrix, raw numeric in code units, category codes"""
            V=np.zeros((len(x),dn))
            for i,c in enumerate(num):
                v=x[c].to_numpy(float)
                if c in cod[r]:st,og=cod[r][c];v=(v-og)/st
                V[:,i]=v
            l=LW[r][None]-.5*((V[:,:,None]-MU[r][None])/SD[r][None])**2-np.log(SD[r][None]);l=l-l.max(2,keepdims=True);p=np.exp(l);p/=p.sum(2,keepdims=True)
            c=(p.cumsum(2)>sample.random((len(x),dn,1))).argmax(2) if sample is not None else p.argmax(2);ii=np.arange(dn);M=np.zeros((len(x),D),'f');u=np.clip((V-MU[r][ii,c])/(4*SD[r][ii,c]),-.99,.99);G=[pd.Index(cats[j]).get_indexer(x[q].astype(str)) for j,q in enumerate(cat)]
            for i in range(dn):M[:,i*(1+S)]=u[:,i];M[np.arange(len(x)),i*(1+S)+1+c[:,i]]=1
            o=dn*(1+S)
            for j in range(len(cat)):M[np.arange(len(x)),o+G[j]]=1;o+=cs[j]
            return M,V,(np.stack(G,1) if G else np.zeros((len(x),0),int))
        X=[]
        for k in range(K):
            r=k%REP;M,_,G=tf(R[r],r,np.random.default_rng(1000+k));X.append(M);o=dn*(1+S)
            for j in range(len(cat)):val[r,o+np.unique(G[:,j])]=True;o+=cs[j]
        X=np.stack(X);valid=np.stack([val[k%REP] for k in range(K)]);gst=[i*(1+S)+1 for i in range(dn)]+list(dn*(1+S)+np.cumsum([0]+cs[:-1])) if cat else [i*(1+S)+1 for i in range(dn)];gsz=[S]*dn+cs;W=max(gsz);ix=np.zeros((len(gst),W),int);gm=np.zeros((len(gst),W),bool)
        for q,(a,w) in enumerate(zip(gst,gsz)):ix[q,:w]=np.arange(a,a+w);gm[q,:w]=True
        ixt=torch.tensor(ix,device=dv);gmt=torch.tensor(gm,device=dv);vl=torch.tensor(valid,device=dv);gv=vl[:,ixt]&gmt[None];tan=torch.tensor(np.arange(dn)*(1+S),device=dv);Xt=torch.tensor(X,device=dv);ko=torch.arange(K,device=dv)[:,None];grp=lambda x:x[:,:,ixt].masked_fill(~gv[:,None],-1e9);tb=time.time()-t0
        torch.manual_seed(7*t.index);ni=vl.sum(1);f0=lambda v:torch.full((K,),v,device=dv);e1=lin(D,128,ni);e2=lin(128,128,f0(128));mu_=lin(128,E,f0(128));lv_=lin(128,E,f0(128));q1=lin(E,128,f0(128));q2=lin(128,128,f0(128));q3=lin(128,D,f0(128));sg=torch.full((K,D),.1,device=dv,requires_grad=True);opt=torch.optim.Adam(e1+e2+mu_+lv_+q1+q2+q3+[sg],lr=1e-3,weight_decay=1e-5,fused=True);dec=lambda z:ap(q3,F.relu(ap(q2,F.relu(ap(q1,z)))));tgt=grp(Xt).argmax(-1)
        for ep in range(EP):
            pm=torch.rand(K,m,device=dv).argsort(1)
            for a in range(0,m,B):
                i=pm[:,a:a+B];x=Xt[ko,i];b=x.shape[1];h=F.relu(ap(e2,F.relu(ap(e1,x))));mu=ap(mu_,h);lv=ap(lv_,h);y=dec(mu+torch.randn_like(mu)*torch.exp(.5*lv));s=sg[:,tan];ln=(((x[:,:,tan]-torch.tanh(y[:,:,tan]))**2/2/(s[:,None]**2)).sum((1,2))+(torch.log(s)*b).sum(1)) if dn else 0.;ce=-torch.log_softmax(grp(y),-1).gather(3,tgt[ko,i][...,None]).sum((1,2,3));kl=-.5*(1+lv-mu**2-lv.exp()).sum((1,2));loss=((ln+ce)*2/b+kl/b).sum();opt.zero_grad();loss.backward();opt.step()
                with torch.no_grad():sg.clamp_(.01,1.)
        ls=float((ln+ce+kl).mean()/b);F_=None
        MUt=torch.tensor(MU,device=dv,dtype=torch.float);SDt=torch.tensor(SD,device=dv,dtype=torch.float);LW2=torch.tensor(LW>-1e8,device=dv);ks=[torch.tensor([k for k in range(K) if k%REP==r],device=dv) for r in range(REP)];sub=lambda p,k:[p[0][k],p[1][k]]
        for r in range(REP):
            F_={g:frame(T,g,cols,ref,num,rep=r)[cols] for g in(3,6,7,8,9)} if F_ is None or os.environ.get('POOLSET','')[:1]=='z' else F_;a_,b_=halves_of(T,r,len(ref));hh=pd.read_parquet(HALF/f'{T}_{r}.parquet');P={'q':t.x.iloc[s_.query][cols],'B':ref.iloc[b_],'h':hh[cols],**{f'g{g}':F_[g] for g in F_}};P={k_:v_ for k_,v_ in P.items() if not os.environ.get('ONLYG') or k_ in ['g'+u_ for u_ in os.environ['ONLYG'].split(',')]};out={};k=ks[r];pe1,pe2,pm_,pl_,p1,p2,p3=[sub(p,k) for p in(e1,e2,mu_,lv_,q1,q2,q3)];sk=sg[k][:,tan];gvk=gv[k];kk=len(k)
            for nm,x in P.items():
                M,V,G=tf(x,r);res=[]
                for a in range(0,len(x),1500):
                    with torch.no_grad():
                        xb=torch.tensor(M[a:a+1500],device=dv)[None].expand(kk,-1,-1);vb=torch.tensor(V[a:a+1500],device=dv,dtype=torch.float);gb=torch.tensor(G[a:a+1500],device=dv);n=xb.shape[1];h=F.relu(ap(pe2,F.relu(ap(pe1,xb))));mu=ap(pm_,h);lv=ap(pl_,h);sd=torch.exp(.5*lv);acc=[]
                        for _ in range(NIT):
                            NS=8;ep=torch.randn(kk,NS,n,E,device=dv);z=(mu[:,None]+ep*sd[:,None]*INF);y=ap(p3,F.relu(ap(p2,F.relu(ap(p1,z.reshape(kk,NS*n,E))))));lw=(-.5*z**2+.5*ep**2+.5*lv[:,None]+np.log(INF)).sum(-1);g_=y[:,:,ixt].masked_fill(~gvk[:,None],-1e9);xr=vb.repeat(NS,1);LS=[]
                            if dn:al=torch.tanh(y[:,:,tan]);dd=(xr[None,:,:,None]-MUt[r][None,None])/(4*SDt[r][None,None]);z2=(dd-al[...,None])/sk[:,None,:,None];lk=(-.5*z2**2-torch.log(sk)[:,None,:,None]-.919-torch.log(4*SDt[r])[None,None]).masked_fill(~LW2[r][None,None],-1e9)
                            for sharp in SHARP:
                                # the ctgan package takes the arg-max of every discrete block, so a sharpened softmax is closer to the true sampler than softmax itself
                                lp=torch.log_softmax(g_*sharp,-1);l=torch.zeros(kk,NS*n,device=dv)
                                if dn:l=l+torch.logsumexp(lp[:,:,:dn,:S]+lk,-1).clamp_min(-30).sum(-1)
                                if len(cat):l=l+lp[:,:,dn:].gather(3,gb.repeat(NS,1)[None,:,:,None].expand(kk,-1,-1,1))[...,0].clamp_min(-7).sum(-1)
                                LS.append(l.reshape(kk,NS,n)+lw)
                            acc.append(torch.stack(LS))
                        A=torch.cat(acc,2);res.append((torch.logsumexp(A.flatten(1,2),1)-np.log(A.shape[1]*A.shape[2])).T.cpu().numpy())
                out[nm]=np.concatenate(res).astype('f')
            np.savez_compressed(od/f'{T}_{r}.npz',**out)
        print(T,'m',m,'D',D,f'prep {tb:.0f}s total {time.time()-t0:.0f}s elbo {ls:.1f}',flush=True)
    ex.shutdown()
if __name__=='__main__':main()
