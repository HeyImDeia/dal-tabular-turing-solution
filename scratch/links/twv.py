"""Check of twins between T06 and T23 / T36 with the hidden group (rul3.py): the sum in T06 and count and deviation in the sister must describe the same quantities. For every pair of rows with the same deviation: likelihood ratio P(count, deviation of the sister | sum, deviation in T06) / P(count, deviation of the sister | same deviation by chance), added to the evidence of lk.py.
usage: [LKPF=posterior file] [RUIN=folder read] [RUOUT=folder written] twv.py T N,N,.. -> columns of RUIN + 12 new ones ; twv.py check"""
import os,sys,time;import numpy as np,pandas as pd,torch,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from src.data import read_table,TABLES
from src.split import split
from scratch.links import lk as K, rul3 as R
from scratch.links.rul import ST
dv=K.dv;_m={}
def model(T):
    """tables of the chance distribution of (count, deviation) in T23 / T36"""
    if T in _m:return _m[T]
    s=R.Rule(T,light=True);d=s.rd;n=np.clip(d['n'],0,R.NM);h=np.bincount(n,minlength=R.NM+1)+.3;h=h/h.sum();v=np.arange(s.vm+1);ps=R.dens(v,s.ref);B=np.zeros((R.NM+1,s.vm+1));B[:R.KB+1]=s.tb;M=.6*s.pk[:,None]*s.gl+.1*h[:,None]*B+.3*h[:,None]*ps[None];q=int(round(.01/ST[T]));c=np.floor(v/q+.5).astype(int);A=np.zeros(c.max()+1);np.add.at(A,c,M.sum(0));_m[T]=(s,M,A,c);return _m[T]
def pair(T,S6,f6,v6,k,v):
    """likelihood ratio for pairs: T06 row (whole part, fraction, deviation code) and row of T (count, deviation code)"""
    s6=R.six();s,M,A,c=model(T);q=pd.DataFrame(dict(S=S6,f=f6,v6=v6,k=k,v=v));u=q.drop_duplicates().reset_index(drop=True);S,f,w6,kk,vv=(u[x].to_numpy() for x in('S','f','v6','k','v'));ok=(S<=R.SM)&(kk>=0)&(kk<=R.NM)&(vv<=s.vm);S0=np.where(ok,S,0);C=R.pmf();O=R.score6(C,R.ZB,ST['T06'],S0,f,w6,s6.W,s6.PZ,R.KG);tot=O.sum(1);k0=np.where(ok,kk,0);O3=O if ST[T]==.01 else R.score6(C,R.ZB,ST[T],S0,f,vv,s6.W,s6.PZ,R.KG);j=O3[np.arange(len(u)),k0];pc=R.ratio(w6,S*100.+f,s6.rd['v'],s6.rd['s']);b=s6.b[(f>0).astype(int)];tt=tot/s6.pS[S0];post=(1-b)*tt/((1-b)*tt+b*pc);v0=np.where(ok,vv,0);ch=M[k0,v0]/np.maximum(A[c[v0]],1e-12);lr=np.where(tot>0,(j/np.maximum(tot,1e-300))/np.maximum(ch,1e-9),1.)
    u['lr']=np.where(ok,np.log(post*lr+(1-post)*1.+1e-3),0.);return q.merge(u,on=['S','f','v6','k','v'],how='left').lr.to_numpy()
def feats(T,X,bs=1500):
    K.info(T);x=K.code(T,X);n=len(X);G=lambda v,t=torch.float32:torch.tensor(np.asarray(v),device=dv,dtype=t);s6=R.six();out=[]
    mine=model(T)[0].code(X) if T!='T06' else s6.code(X)
    for S in(['T23','T36'] if T=='T06' else ['T06']):
        L=K.lrs(T,S);b=K.info(S);z=b['X'];w=G(b['w']);W=float(b['w'].sum());LL={c:G(np.log(L[c])) for c in K.CAT};tq=read_table(S);y=np.asarray(tq.y);q=np.asarray(split(tq).query);ix=__import__('scratch.donorlink.cbase',fromlist=['index']).index[list(TABLES).index(S)];p=np.load(K.PF)['PO'][ix][:,0];ww=np.where(y==0,1.,0.);ww[q]=np.where(y[q]<0,p,ww[q]);ref=tq.x[ww>.03].reset_index(drop=True);assert len(ref)==len(b['w']);rs=(model(S)[0] if S!='T06' else s6).code(ref)
        v=np.sort(z['n1']);m=len(v);t_=K.tol(T,S);xx=x['n1'];cn=np.searchsorted(v,xx+t_)-np.searchsorted(v,xx-t_);i=np.clip(np.searchsorted(v,xx),20,m-20);wd=np.maximum(v[np.minimum(i+20,m-1)]-v[np.maximum(i-20,0)],1.);dens=40/m/wd;lp=np.log(np.maximum(np.maximum(np.minimum(dens,.5),(cn-2)/m),.3/m))
        zi={c:G(z[c],torch.long) for c in K.CAT};xi={c:G(x[c],torch.long) for c in K.CAT};v1,v2=G(xx),G(z['n1']);I=[];J=[];A=[];MM=[]
        for s in range(0,n,bs):
            e=slice(s,s+bs);C={c:LL[c][xi[c][e]][:,zi[c]] for c in K.CAT};eq=(v1[e][:,None]-v2[None]).abs()<=t_;a=sum(C.values())+torch.log(w+1e-6);mm=sum((C[c]<=0).to(torch.int8) for c in K.CAT);h=eq&(a>-6);i_,j_=torch.nonzero(h,as_tuple=True);I.append((i_+s).cpu().numpy());J.append(j_.cpu().numpy());A.append(a[h].cpu().numpy());MM.append(mm[h].cpu().numpy())
        I,J,A,MM=map(np.concatenate,(I,J,A,MM));A=A-lp[I]
        if T=='T06':l=pair(S,mine['S'][I],mine['f'][I],mine['v'][I],rs['n'][J],rs['v'][J])
        else:l=pair(T,rs['S'][J],rs['f'][J],rs['v'][J],mine['n'][I],mine['v'][I])
        def lse(a,u):
            o=np.full(n,-14.);np.maximum.at(o,I[u],a[u]);r=np.zeros(n);np.add.at(r,I[u],np.exp(a[u]-o[I[u]]));return np.where(r>0,o+np.log(np.maximum(r,1e-9)),-14.)
        full=MM==0;al=np.ones(len(I),bool);tb=np.zeros(n);np.add.at(tb,I[full],(b['w'][J]*np.exp(np.minimum(l,3)))[full]);t0=np.zeros(n);np.add.at(t0,I[full],b['w'][J][full]);mx=np.full(n,-7.);np.maximum.at(mx,I[full],l[full]+np.log(b['w'][J][full]))
        out.append(np.column_stack([lse(A+l,al)-np.log(W),lse(A+l,al)-lse(A,al),lse(A+l,full)-np.log(W),np.log(.05+tb),np.log(.05+tb)-np.log(.05+t0),mx]))
    o=np.hstack(out);return np.hstack([o,np.zeros((n,12-o.shape[1]))]).astype('f4')
NAMES=['soft','change of soft','full twins','twins','change of twins','best fit']
if __name__=='__main__':
    t0=time.time();au=lambda a,b:(lambda r:(r[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(pd.Series(np.r_[a,b]).rank().to_numpy())
    if sys.argv[1]=='check':
        for T in(sys.argv[2].split(',') if len(sys.argv)>2 else K.COL):
            t=read_table(T);y=np.asarray(t.y);q=np.zeros(len(y),bool);q[np.asarray(split(t).query)]=True;S=pd.read_parquet(f'scratch/links/raw/z242_{T}.parquet');g=S.pop('__g').to_numpy();S=S[[c for c in S.columns if c in t.x.columns]];rg=np.random.default_rng(0);k=np.sort(np.concatenate([rg.permutation(np.flatnonzero(g==c))[:3000] for c in range(10)]));F=feats(T,S.iloc[k].reset_index(drop=True));gk=g[k];H=feats(T,t.x[q&(y==0)].reset_index(drop=True));Q=feats(T,t.x[y<0].reset_index(drop=True))
            for i,S_ in enumerate(['T23','T36'] if T=='T06' else ['T06']):
                for j,nm in enumerate(NAMES):c=6*i+j;print(f'{T} in {S_} {nm:16s} hold-out reals above G1..G9',' '.join(f'{au(H[:,c],F[gk==h,c]):.3f}' for h in range(1,10)),'| means hold-out %.2f test %.2f sim reals %.2f'%(H[:,c].mean(),Q[:,c].mean(),F[gk==0,c].mean()))
                tw=lambda Z:Z[:,6*i+3]-Z[:,6*i+4]>np.log(.5);bad=lambda Z:Z[:,6*i+3]<np.log(.25);print('   share with a full twin: hold-out %.3f, simulated'%tw(H).mean(),' '.join(f'{tw(F[gk==h]).mean():.3f}' for h in range(10)),'| of these refuted: hold-out %.3f, simulated'%(bad(H)[tw(H)].mean()),' '.join(f'{bad(F[gk==h])[tw(F[gk==h])].mean():.2f}' for h in range(10)),f'{time.time()-t0:.0f}s',flush=True)
        sys.exit()
    T=sys.argv[1];I=Path(os.environ.get('RUIN','scratch/links/lk5'));D=Path(os.environ.get('RUOUT','scratch/links/lk8'));D.mkdir(exist_ok=True)
    from scratch.links.lk5 import rowsf
    for N in map(int,sys.argv[2].split(',')):
        f=D/f'z{N}_{T}.npy'
        if f.exists():continue
        X=pd.concat(rowsf(T,N)[0],ignore_index=True);G=feats(T,X);L=np.load(I/f.name);assert len(L)==len(G),(len(L),len(G));np.save(f.with_suffix('.tmp.npy'),np.hstack([L,G]).astype('f2'));f.with_suffix('.tmp.npy').replace(f);print(T,N,L.shape,'+',G.shape,f'{time.time()-t0:.0f}s',flush=True)
