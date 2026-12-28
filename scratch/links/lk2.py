"""Comparison of rows with the records of the sister tables T03, T13, T16 (rows of the competition's own tables only). Shared number columns obey exact straight lines (al5.py), categories go through level maps learned on twins.
Reference rows of a sister: visible reals (weight 1), unlabelled test rows (weight = probability of being real from an earlier file).
usage: lk2.py T N,N,.. -> scratch/links/lk/z<N>_<T>.npy ; lk2.py check"""
import os,sys,time,numpy as np,pandas as pd,torch,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from src.data import TABLES,read_table
from src.split import split
dv='cuda' if torch.cuda.is_available() else 'cpu';PF=os.environ.get('LKPF','scratch/donorlink/final_n13.npz')
NUM={'T03':dict(m1='f02',m2='f03',m3='f04',m4='f10',m5='f05'),'T13':dict(m1='f10',m2='f03',m3='f02',m4='f08',m6='f05'),'T16':dict(m1='f03',m2='f07',m3='f09',m4='f08',m5='f11',m6='f01')}
CATC={'T03':dict(k1='f01',k2='f06',k5='f07',k3='f08',k4='f09'),'T13':dict(k1='f04',k2='f09',k5='f07',k3='f06',k4='f01'),'T16':dict(k1='f02',k2='f05',k5='f10',k3='f04',k4='f12')}
# u(T) = a*v(S) + b, tolerance = half a rounding step of both tables
LIN={('T03','T13'):dict(m1=(1.017215,.016688,.00084),m2=(1.007773,.002101,.00032),m3=(.93285,-.007529,4.7e-6),m4=(1.019395,.001494,3.4e-5)),('T03','T16'):dict(m1=(.997457,.046223,.00015),m2=(.98235,.00675,6e-5),m3=(1.013289,-.005911,4.8e-6),m4=(1.01597,-.016142,2.5e-5),m5=(1.038567,-.011573,4.1e-5)),('T13','T16'):dict(m1=(.980594,.029024,.00083),m2=(.974788,.004608,.00031),m3=(1.086228,.001738,4.9e-6),m4=(.996639,-.0173,3.4e-5),m6=(.992919,-.027455,.00028))}
CAT=['k1','k2','k5','k3','k4'];FAM=list(NUM);_c={}
def line(T,S,m):
    if (T,S) in LIN:return LIN[T,S].get(m)
    r=LIN[S,T].get(m);return None if r is None else (1/r[0],-r[1]/r[0],r[2]/r[0])
def refine():
    """exact lines from the full precision alignment (lines.json, made by al5.py) instead of the rounded constants"""
    import json
    P={tuple(k.split('-')):dict(num=v) for k,v in json.load(open('scratch/links/lines.json',encoding='utf-8')).items()}
    for (T,S),L in LIN.items():
        o=P.get((T,S))
        for c,e,a,b,t in (o['num'] if o else []):
            for m in L:
                if NUM[T][m]==c and NUM[S].get(m)==e and abs(a-L[m][0])<1e-4:L[m]=(float(a),float(b),max(float(t),L[m][2]))
refine()
def info(T):
    if T in _c:return _c[T]
    from scratch.donorlink.cbase import y as YA,index
    t=read_table(T);y=np.asarray(t.y);q=np.asarray(split(t).query);ix=index[list(TABLES).index(T)];p=np.load(PF)['PO'][ix][:,0];w=np.where(y==0,1.,0.);w[q]=np.where(y[q]<0,p,w[q]);k=w>.03;R=t.x[y==0];o=dict(lv={c:sorted(R[CATC[T][c]].astype(str).unique()) for c in CAT});_c[T]=o;o['X']=code(T,t.x[k]);o['w']=w[k];o['R']={m:np.sort(R[c].to_numpy(float)) for m,c in NUM[T].items()};return o
def code(T,X):
    o=_c[T];d={m:X[c].to_numpy(float) for m,c in NUM[T].items()}
    for c,l in o['lv'].items():d[c]=X[CATC[T][c]].astype(str).map({v:i for i,v in enumerate(l)}).fillna(len(l)).to_numpy().astype(int)
    return d
def lrs(T,S):
    if (T,S) in _c:return _c[T,S]
    a,b=info(T),info(S);ka,kb=a['w']>.9,b['w']>.9;A={k:v[ka] for k,v in a['X'].items()};B={k:v[kb] for k,v in b['X'].items()};na,nb=ka.sum(),kb.sum();N=np.ones((na,nb),bool);nm=[m for m in NUM[T] if m in NUM[S] and line(T,S,m)]
    for m in nm:q=line(T,S,m);N&=np.abs(A[m][:,None]-q[0]*B[m][None]-q[1])<=q[2]
    I,J=np.nonzero(N);g=(np.bincount(I,minlength=na)[I]==1)&(np.bincount(J,minlength=nb)[J]==1);I,J=I[g],J[g];L={}
    for c in CAT:
        sa,sb=len(a['lv'][c])+1,len(b['lv'][c])+1;n=np.zeros((sa,sb));np.add.at(n,(A[c][I],B[c][J]),1);pa=(np.bincount(A[c],minlength=sa)+.3)/(na+.3*sa);pb=(np.bincount(B[c],minlength=sb)+.3)/(nb+.3*sb);E=len(I)*pa[:,None]*pb[None];r=(np.maximum(n-.02*E,0)+.4)/(.98*E+.4);r[-1]=.05;r[:,-1]=.05;L[c]=np.minimum(r,1/np.maximum(pa[:,None],pb[None]))
    _c[T,S]=L;_c[T,S,'n']=len(I);return L
def feats(T,X,cut=None,bs=1500):
    info(T);x=code(T,X);n=len(X);O=[];G=lambda v,t=torch.float32:torch.tensor(np.asarray(v),device=dv,dtype=t);f8=torch.float64
    if cut is None:
        from scratch.donorlink.cuts import load
        t=read_table(T);h=load(T)[:len(t.x.columns)]>0;oc=list(t.num)+list(t.cat);sd={c:bool(h[oc.index(c)]) for c in t.x.columns};cut={k:sd[c] for k,c in {**NUM[T],**CATC[T]}.items()}
    for S in FAM:
        if S==T:continue
        L=lrs(T,S);b=info(S);z=b['X'];w=G(b['w']);W=w.sum();nm=[m for m in NUM[T] if m in NUM[S] and line(T,S,m)];LL={c:G(np.log(L[c])) for c in CAT};out=[];ref={}
        for m in nm:
            q=line(T,S,m);zz=q[0]*z[m]+q[1];v=np.sort(zz);M=len(v);xx=x[m];cn=np.searchsorted(v,xx+q[2])-np.searchsorted(v,xx-q[2]);i=np.clip(np.searchsorted(v,xx),15,M-15);wd=np.maximum(v[np.minimum(i+15,M-1)]-v[np.maximum(i-15,0)],2*q[2]);p=np.clip(30/M*2*q[2]/wd,.05/M,1.);atom=cn>=max(8,.01*M);p=np.where(atom,cn/M,p);rk=lambda s:(np.searchsorted(v,s,'left')+np.searchsorted(v,s,'right'))/2/M;ref[m]=(G(xx,f8),G(zz,f8),q[2],G(np.log(p)),G(rk(xx)),G(rk(zz)),G(atom.astype('f4')))
        zi={c:G(z[c],torch.long) for c in CAT};xi={c:G(x[c],torch.long) for c in CAT}
        for s in range(0,n,bs):
            e=slice(s,s+bs);C={c:LL[c][xi[c][e]][:,zi[c]] for c in CAT};EQ={};NM={};K1={}
            for m in nm:u,v,t_,lp,ru,rv,at=ref[m];eq=(u[e][:,None]-v[None]).abs()<=t_;EQ[m]=eq;NM[m]=torch.where(eq,-lp[e][:,None],-7.);K1[m]=torch.where((ru[e][:,None]-rv[None]).abs()<=.055,2.2,-4.);K1[m]=torch.where(eq,torch.maximum(K1[m],torch.minimum(-lp[e][:,None],torch.tensor(2.2,device=dv))),K1[m])
            mm=sum((C[c]<=0).to(torch.int8) for c in CAT);ne=sum(EQ[m].to(torch.int8) for m in nm);na_=sum((EQ[m]&(ref[m][6][e][:,None]<1)).to(torch.int8) for m in nm);lw=torch.log(w+1e-6);A=sum(C.values())+sum(NM.values())+lw;top=A.topk(2,1).values;full=((ne==len(nm))&(mm==0)).float()*w;k1=sum(torch.log(.83*C[c].exp()+.17) for c in CAT)+sum(K1.values())+lw;t1=k1.topk(2,1).values;cl=torch.log
            o=[cl(.02+full.sum(1)),torch.logsumexp(A,1)-cl(W),top[:,0],top[:,1],torch.logsumexp(k1,1)-cl(W),t1[:,0],t1[:,1]]
            for side in(True,False):
                ks=[c for c in list(CAT)+nm if cut[c]==side]
                if ks:h=sum(C[c] if c in C else NM[c] for c in ks)+lw;o.append(torch.logsumexp(h,1)-cl(W))
                else:o.append(torch.zeros(len(w[:1].expand(len(xi['k1'][e]))),device=dv))
            nr=sum(((ref[m][4][e][:,None]-ref[m][5][None]).abs()<=.055).to(torch.int8) for m in nm);o+=[cl(.05+((nr==len(nm))).float()@w),cl(.05+((nr==len(nm))&(mm==0)).float()@w)]
            # single values: how many number columns hold a value of the sister, and how many of them come from one record
            vm=torch.stack([(EQ[m].float()*w).max(1).values*(1-ref[m][6][e]) for m in nm],1);lift=torch.stack([-ref[m][3][e] for m in nm],1);o+=[vm.sum(1),(vm*lift).sum(1),(na_.float()*w).max(1).values,(sum(torch.where(EQ[m],-ref[m][3][e][:,None],0.) for m in nm)*w).max(1).values]
            out.append(torch.stack(o,1))
        O.append(torch.cat(out).cpu().numpy())
    a,b=O;J=np.column_stack([np.logaddexp(a[:,1],b[:,1]),np.logaddexp(a[:,4],b[:,4]),np.maximum(a[:,13],b[:,13]),np.maximum(a[:,14],b[:,14]),np.log(np.exp(a[:,0])+np.exp(b[:,0]))]);return np.hstack([a,b,J]).astype('f4')
NAMES=['twins','soft','best','second','g1 sum','g1 best','g1 second','block A','block B','near all numbers','near and equal','values','value lift','one record','one record lift']
if __name__=='__main__':
    t0=time.time();K=len(NAMES);tw=lambda F:(F[:,0]>np.log(.5))|(F[:,K]>np.log(.5))
    if sys.argv[1]=='check':
        for T in FAM:
            t=read_table(T);y=np.asarray(t.y);s=split(t);F=feats(T,t.x);print(T,{S:_c[T,S,'n'] for S in FAM if S!=T},'one-to-one partners')
            q=np.zeros(len(y),bool);q[np.asarray(s.query)]=True;from scratch.donorlink.cbase import index
            p=np.zeros(len(y));p[np.asarray(s.query)]=np.load(PF)['PO'][index[list(TABLES).index(T)]][:,0]
            for nm_,m in [('visible',(y==0)&~q),('hold-out',q&(y==0)),('test p>.8',(y<0)&(p>.8)),('test p<.2',(y<0)&(p<.2)),('labelled syn',y>0)]:print(f'  {T} {nm_:12s} {m.sum():5d} full twin {tw(F[m]).mean():.3f} | means',' '.join(f'{NAMES[i%K] if i<2*K else "joint"} {v:.1f}' for i,v in enumerate(F[m].mean(0)) if i<K or i>=2*K))
        print(f'{time.time()-t0:.0f}s');sys.exit()
    T=sys.argv[1];D=Path(os.environ.get('LKDIR','scratch/links/lk'));D.mkdir(exist_ok=True)
    for N in sys.argv[2].split(','):
        f=D/f'z{N}_{T}.npy'
        if f.exists():continue
        X=pd.read_parquet(f'scratch/links/raw/z{N}_{T}.parquet');F=feats(T,X);np.save(f.with_suffix('.tmp.npy'),F.astype('f2'));f.with_suffix('.tmp.npy').replace(f);g=X['__g'].to_numpy();h=tw(F);print(T,N,F.shape,f'{time.time()-t0:.0f}s | rows with a full twin','real %.3f'%h[g==0].mean(),' '.join(f'G{k} {h[g==k].mean():.3f}' for k in range(1,10)),flush=True)
