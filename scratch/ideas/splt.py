"""Colab (build folder): NATURAL link inputs for a twin batch whose sources and real rows are rows of the linked table S (simsis.py). A record in the hidden sample of T stands among the visible reals of S with probability v, among its test reals with probability t, else nowhere in S; a row taken FROM S always stands there. So every record gets one fixed draw (splk.py: nw = 1 kept, weight of a random test real, 0 removed) and for all rows made in one world (one hidden sample) the list of S is thinned by the draws of the records in that sample; a real row (class 10) gets the list of a random world of its surrounding whose sample holds it. All comparisons (lk.py 29, lk7.py 32, rul.py 9 columns) as in the normal batches; the 12 columns of lk5.py stay NaN.
usage: LKPF=scratch/donorlink/post10_k2.npz splt.py T S N -> LKTW (default links)/t<N>_<T>.npy (cached rows of the batch in cache order x 82), links/t<N>_<T>_grp.npz (g r c k id)"""
import sys,os,time
T,S,N=sys.argv[1],sys.argv[2],int(sys.argv[3]);os.environ.update(REPOFF=str(4+4*N),POOLSET=f'z{N}',HALFDIR=f'halfz{N}',VL='1',G5FILE='1',G9BIN='1',AUG=f'augz{N}',MCZ='3000',SP10='1')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from src.data import read_table
from src.split import split
from scratch.links import lk as K,lk7 as L7,rul as RU
from scratch.donorlink.icrows import table
from scratch.donorlink.evadda import order
from scratch.donorlink.igfeat import load
from scratch.donorlink.worlds import ctx_pos,zrows,size
from scratch.donorlink.ddpmz2 import FAC
LT=Path(os.environ.get('LKTW','links'));t0=time.time();t=read_table(T);a=np.load(f'scratch/ideas/t/sis/{T}_{S}_all.npz');cols=[str(c) for c in a['cols']];num=set(map(str,a['num']));PX=pd.DataFrame({c:(a['c_'+c] if c in num else a['c_'+c].astype(str).astype(object)) for c in cols});ok=np.ones(len(PX),bool)
for c in cols:
    if c not in num:ok&=PX[c].isin(set(t.x[c].astype(str))).to_numpy()
sp=os.environ.get('SPOOL','')
if not sp:ok&=~(a['mhold']|a['mtest']|a['mlab'])
elif sp!='all':ok&=np.load(sp)['use']
EL=a[f'elig_{N-300}']&ok[:,None,None];smp=lambda r,c,m,seed:np.sort(np.random.default_rng(seed).choice(np.flatnonzero(EL[:,r,c]),m,replace=False));ix=t.index;SDc=4+4*N
def hidden(g,r,c,k):
    if g in(1,2,4,5):return smp(r,c,size(T),[SDc,ix,r,c,10*g+k,1])
    if g==3:return smp(r,c,size(T,1.),[int(f'8{N}'),ix,k,1])
    if g==8:return smp(r,c,size(T,1.),[800+10*N,ix,k//3,1])
    if g==6:return smp(r,c,size(T,(1.,FAC[1],1.)[k//8]),[int(f'5{N}'),ix,k//8,k%8])
    if g==9:return smp(r,c,size(T,(1.,1.1,.95)[k%2]),[int(f'6{N}'),ix,k,1])
    if g==7:return smp(r,c,size(T,(1.,1.1,.95)[k%2]),[int(f'7{N}'),ix,k,1])
    raise SystemExit(f'G{g}: seeds unknown')
XS,GG=[],[]
for r in range(4):
    h=pd.read_parquet(Path('scratch/donorlink/sim')/f'halfz{N}'/f'{T}_{r}.parquet');_,sz,okk=load(T,r,[f'ig14z{N}']);od=order(sz,h['__g'].to_numpy());w=od[okk[od]];p=table(T,r);nA,z=p['nA'],p['sz'];k=np.full(len(p['D']),-1);k[z[3]:z[4]]=h['__k']
    for i,g in enumerate((3,6,7,8,9)):k[z[4+i]:z[5+i]]=zrows(T,g,r)['__k'].to_numpy()
    X=p['D'].iloc[nA:].reset_index(drop=True).iloc[w].reset_index(drop=True);g=np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'].astype(int);assert len(X)==len(g);XS.append(X);GG.append(np.c_[g,np.full(len(g),r),p['fold'][nA:][w],k[nA:][w]])
X=pd.concat(XS,ignore_index=True);G=np.concatenate(GG);m=np.load(f'scratch/donorlink/vs/rb/z{N}_{T}.npz');ID=np.full(len(G),-1);w10=np.flatnonzero(G[:,0]==10);assert len(w10)==len(m['id']) and (G[w10,1]==m['r']).all() and (G[w10,2]==m['c']).all();ID[w10]=m['id'];chk=np.random.default_rng(0).choice(w10,200) if len(w10) else w10;assert all(str(X.iloc[i][c])==str(PX.iloc[ID[i]][c]) if c not in num else abs(float(X.iloc[i][c])-float(PX.iloc[ID[i]][c]))<1e-5 for i in chk for c in cols)
print(T,N,'rows',len(X),'classes',np.bincount(G[:,0],minlength=100)[[*range(11),99]].tolist(),f'{time.time()-t0:.0f}s',flush=True)
K.info(T);b0=K.info(S);K.lrs(T,S);[K.lrs(T,q) for q in K.COL if q!=T];
# place of every row of the list in the reference list of S (lk.info keeps the rows with weight > .03 in table order) and one draw per record (rates as in splk.py)
from scratch.donorlink.cbase import index as IX_
from src.data import TABLES
from scratch.links.pool import match
_s=read_table(S);_y=np.asarray(_s.y);_q=np.asarray(split(_s).query);_p=np.load(K.PF)['PO'][IX_[list(TABLES).index(S)]][:,0];_w=np.where(_y==0,1.,0.);_w[_q]=np.where(_y[_q]<0,_p,_w[_q]);_k=np.flatnonzero(_w>.03);assert len(_k)==len(b0['w']);vis=np.searchsorted(_k,a['pos']);assert (_k[vis]==a['pos']).all()
if os.environ.get('NWF'):nw=np.load(os.environ['NWF'])['nw']
else:
    q=np.asarray(split(t).query);y=np.asarray(t.y);R_=t.x.iloc[np.r_[np.sort(split(t).ref),q[y[q]==0]]].reset_index(drop=True);w_=b0['w'];wt=np.where(b0['vis'],0,w_);M_=match(T,K.code(T,R_),S,b0['X']);pv=M_[:,b0['vis']].any(1).mean();pt=(1-np.prod(1-M_*np.minimum(wt,.999),1)).mean();M_=match(T,K.code(T,PX),S,b0['X']);sf=M_[np.arange(len(PX)),vis].mean();M_[np.arange(len(PX)),vis]=False;cv_=M_[:,b0['vis']].any(1).mean();ct=(1-np.prod(1-M_*np.minimum(wt,.999),1)).mean();v_=(pv-cv_)/(1-cv_);te=(pt-ct)/(1-ct);rq=np.random.default_rng([31,int(T[1:]),int(S[1:])]);u_=rq.random(len(PX));kd=np.where(u_<v_,0,np.where(u_<v_+te,1,2));wte=w_[~b0['vis']];nw=np.where(kd==0,1.,np.where(kd==1,rq.choice(wte,len(PX),p=wte/wte.sum()),0.));print(f'full twin of own reals among the visible reals of {S} {pv:.3f}, its test reals {pt:.3f}; chance {cv_:.3f} {ct:.3f}; a row finds itself {sf:.3f} -> v {v_:.3f} t {te:.3f}; kept / as a test row / removed',np.bincount(kd,minlength=3).tolist(),flush=True)

O=np.full((len(X),82),np.nan,'f4');cv=L7.Cover(T);rl=RU.Rule(T);print('models ready',f'{time.time()-t0:.0f}s',flush=True)
R9=rl.feats(X);O[:,73:82]=0;O[:,73:73+R9.shape[1]]=R9;ctx={(r,c):ctx_pos(T,r,c) for r in range(4) for c in(0,1)};lg=lambda v:np.log(.1+v)
def seven(x,r,c):
    """lk7.feats for rows of one split and context fold"""
    A=K.code(T,x);own=L7.sibs(T,T,A,K.code(T,t.x.iloc[ctx[r,c]]),np.ones(len(ctx[r,c]),'f4'));sb=cv.sister(x);k=L7.key(x,cv.num);tw=[(b[:,0]>.5) for b in sb];p0=[cv.predict(cv.frame(x,sb,0,i),k,i,0) for i in(0,1)];p1=[cv.predict(cv.frame(x,sb,1,i),k,i,1) for i in(0,1)];PS=L7.PS;lo=lambda p:np.log(p/(1-p));su=lambda w,p:np.where(w,np.log(p/PS),np.log((1-p)/(1-PS)));s0=[su(tw[i],p0[i]) for i in(0,1)];s1=[su(tw[i],p1[i]) for i in(0,1)]
    return np.column_stack([lg(own),lg(sb[0]),lg(sb[1]),lg(own[:,1:4].sum(1)+sb[0][:,1:4].sum(1)+sb[1][:,1:4].sum(1)),lg(sb[0][:,1:4].sum(1)+sb[1][:,1:4].sum(1)),lo(p0[0]),lo(p0[1]),lo(p1[0]),lo(p1[1]),s0[0],s0[1],s1[0],s1[1],s0[0]+s1[1],s0[1]+s1[0],(s0[0]+s1[1]+s0[1]+s1[0])/2,lo(1-(1-p0[0])*(1-p1[1]))])
def thin(H):
    w=b0['w'].copy();w[vis[H]]=nw[H];q=w>0;K._c[S]=dict(b0,w=w[q],vis=b0['vis'][q],X={c:v[q] for c,v in b0['X'].items()})
CUT=None
if os.environ.get('OLDCUT'):
    # T23 only: my packs hold the link inputs of NX17, made with the old block cut (cut1.npz)
    c1={'f04':-1,'f10':1,'f01':1,'f02':-1,'f03':-1,'f05':1,'f06':1,'f07':1,'f08':-1,'f09':1};assert T=='T23';CUT={k:c1[c]>0 for k,c in K.COL[T].items()};CUT['e']=CUT['e1']
def do(i,r,c):
    x=X.iloc[i].reset_index(drop=True);O[i,:29]=K.feats(T,x,cut=CUT);O[i,41:73]=seven(x,r,c)
if os.environ.get('CHECK'):
    # normal batch rows through the same code with the full list: must give the stored inputs (own reference reals of the twin batch = those of the normal batch)
    i=np.flatnonzero((G[:,0]==0)&(G[:,1]==0));[do(i[G[i,2]==c],0,c) for c in(0,1)];LT.mkdir(parents=True,exist_ok=True);np.save(LT/'chk.npy',O[i]);print('check rows written',len(i))
F=G[:,0]*1000+G[:,1]*200+G[:,2]*100+G[:,3];gs=np.unique(F[(G[:,0]>0)&(G[:,0]<10)&(G[:,3]>=0)]);HS={}
for f in gs:
    g,r,c,k=f//1000,f//200%5,f//100%2,f%100
    if str(g) in os.environ.get('ABS','7,9').split(','):continue
    HS[f]=hidden(g,r,c,k)
rg=np.random.default_rng([5,ix,N]);wl=np.full(len(G),-1)
for r in range(4):
    for c in(0,1):
        fs=[f for f in HS if f//200%5==r and f//100%2==c];M=np.zeros((len(fs),len(PX)),bool)
        for j,f in enumerate(fs):M[j,HS[f]]=True
        i=w10[(G[w10,1]==r)&(G[w10,2]==c)];q=rg.random((len(fs),len(i)))*M[:,ID[i]];wl[i]=np.where(q.max(0)>0,np.array(fs)[q.argmax(0)],-1);print('surrounding',r,c,'worlds',len(fs),'real rows',len(i),'without a world',int((wl[i]<0).sum()),flush=True)
sh=[]
for n_,(f,H) in enumerate(HS.items()):
    thin(H);i=np.flatnonzero((F==f)&(G[:,0]<10));j=np.flatnonzero(wl==f);sh.append((K._c[S]['w'].sum()/b0['w'].sum()));do(np.r_[i,j],f//200%5,f//100%2)
    if n_%30==0:print(n_,'of',len(HS),'worlds',f'{time.time()-t0:.0f}s',flush=True)
K._c[S]=b0
for i in np.flatnonzero((G[:,0]==10)&(wl<0)):thin(np.array([ID[i]]));do(np.array([i]),G[i,1],G[i,2])
K._c[S]=b0;LT.mkdir(parents=True,exist_ok=True);np.save(LT/f't{N}_{T}.npy',O.astype('f2'));np.savez(LT/f't{N}_{T}_grp.npz',G=G.astype('i2'),ID=ID,wl=wl);tw=(O[:,1]>np.log(.5))|(O[:,14]>np.log(.5));print(T,N,'weight of the thinned list %.3f'%np.mean(sh),'rows with a full twin (S, any): real %.3f %.3f |'%((O[w10,1]>np.log(.5)).mean(),tw[w10].mean()),' '.join(f'G{g} {(O[G[:,0]==g,1]>np.log(.5)).mean():.3f} {tw[G[:,0]==g].mean():.3f}' for g in range(1,10) if (G[:,0]==g).any()),f'{time.time()-t0:.0f}s SPLTDONE',flush=True)
