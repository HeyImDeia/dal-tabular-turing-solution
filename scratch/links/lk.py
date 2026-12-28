"""Comparison of rows with the records of the sister tables T36, T23, T06 (rows of the competition's own tables only). Every column of the three tables has its partner: numbers agree up to the coarser rounding step, categories through level maps learned on confident twins.
Reference rows of a sister: visible reals (weight 1) and unlabelled test rows (weight = probability of being real from an earlier file).
feats(T, X) -> features per row, 13 per sister + 3 joint ones.
usage: [LKPF=file with PO, the row posterior] [LKDIR=folder] lk.py T N,N,.. -> scratch/links/lk/z<N>_<T>.npy (all cached rows of the batch in cache order) ; lk.py check"""
import os,sys,time,numpy as np,pandas as pd,torch,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from src.data import TABLES,read_table
from src.split import split
from scratch.donorlink.latt import grid
dv='cuda' if torch.cuda.is_available() else 'cpu'
COL={'T36':dict(n1='f01',n2='f10',c7='f02',c4='f04',c2='f05',c3='f07',d3='f09',cr='f08',e1='f03',e2='f06'),'T23':dict(n1='f10',n2='f04',c7='f08',c4='f09',c2='f06',c3='f02',d3='f05',cr='f07',e1='f01',e2='f03'),'T06':dict(n1='f05',c7='f10',c4='f02',c2='f07',c3='f03',d3='f04',cr='f06',e1='f01',e2='f08')}
DIV={'T36':1,'T23':10,'T06':1};CAT=['c7','c4','c2','c3','d3','cr','e'];PF=os.environ.get('LKPF','scratch/donorlink/final_n13.npz')
_c={}
def info(T):
    """lattices, level lists, reference rows and weights of a table"""
    if T in _c:return _c[T]
    from scratch.donorlink.cbase import y as YA,index
    t=read_table(T);y=np.asarray(t.y);q=np.asarray(split(t).query);ix=index[list(TABLES).index(T)];p=np.load(PF)['PO'][ix][:,0];w=np.where(y==0,1.,0.);assert len(q)==len(ix) and (YA[ix]==y[q]).all();w[q]=np.where(y[q]<0,p,w[q]);k=w>.03;R=t.x[y==0];g={c:grid(R[COL[T][c]].to_numpy(float)) for c in('n1','n2') if c in COL[T]}
    lv={c:sorted(R[COL[T][c]].astype(str).unique()) for c in('c7','c4','c2','c3','d3','cr')};ec=sorted((R[COL[T]['e1']].astype(str)+'|'+R[COL[T]['e2']].astype(str)).unique());z={c:np.round((R[COL[T][c]].to_numpy(float).min()-g[c][1])/g[c][0]) for c in g};o=dict(g=g,z=z,lv=lv,ec=ec);_c[T]=o;o['X']=code(T,t.x[k]);o['w']=w[k];o['vis']=(y==0)[k];return o
def code(T,X):
    o=_c[T];d={}
    for c in('n1','n2'):
        if c not in COL[T]:continue
        g=o['g'][c];v=np.round((X[COL[T][c]].to_numpy(float)-g[1])/g[0])-o['z'][c];d[c]=(v/DIV[T] if c=='n1' else v).astype('f4')
    for c,l in o['lv'].items():d[c]=X[COL[T][c]].astype(str).map({v:i for i,v in enumerate(l)}).fillna(len(l)).to_numpy().astype(int)
    d['e']=(X[COL[T]['e1']].astype(str)+'|'+X[COL[T]['e2']].astype(str)).map({v:i for i,v in enumerate(o['ec'])}).fillna(len(o['ec'])).to_numpy().astype(int);return d
def tol(T,S):return .1 if 'T23' not in(T,S) else .51
def lrs(T,S,rounds=3):
    """likelihood ratio of every pair of levels, twin against chance, learned on one-to-one partners that agree in all other columns"""
    if (T,S) in _c:return _c[T,S]
    a,b=info(T),info(S);ka,kb=a['w']>.9,b['w']>.9;A={k:v[ka] for k,v in a['X'].items()};B={k:v[kb] for k,v in b['X'].items()};na,nb=ka.sum(),kb.sum();num=[c for c in('n1','n2') if c in A and c in B];N=np.ones((na,nb),bool)
    for c in num:N&=np.abs(A[c][:,None]-B[c][None])<=(tol(T,S) if c=='n1' else .1)
    # first guess: levels by association on number matches
    size=lambda o,c:(len(o['lv'][c]) if c!='e' else len(o['ec']))+1
    L={}
    def est(M,c,phi):
        I,J=np.nonzero(M);g=(np.bincount(I,minlength=na)[I]==1)&(np.bincount(J,minlength=nb)[J]==1);I,J=I[g],J[g];sa,sb=size(a,c),size(b,c);n=np.zeros((sa,sb));np.add.at(n,(A[c][I],B[c][J]),1);pa=(np.bincount(A[c],minlength=sa)+.3)/(na+.3*sa);pb=(np.bincount(B[c],minlength=sb)+.3)/(nb+.3*sb);E=len(I)*pa[:,None]*pb[None];r=(np.maximum(n-phi*E,0)+.4)/((1-phi)*E+.4);r[-1]=.05;r[:,-1]=.05;return np.minimum(r,1/np.maximum(pa[:,None],pb[None])),len(I),n
    from scratch.donorlink import linkt as K
    ca=K.cv(T,read_table(T).x.iloc[:1]) # makes sure the old maps load
    old={}
    for Q,o,k in((T,a,ka),(S,b,kb)):
        t=read_table(Q);y=np.asarray(t.y);q=np.asarray(split(t).query);old[Q]=None
    def oldcode(Q):
        t=read_table(Q);y=np.asarray(t.y);from scratch.donorlink.cbase import index
        q=np.asarray(split(t).query);p=np.load(PF)['PO'][index[list(TABLES).index(Q)]][:,0];w=np.where(y==0,1.,0.);w[q]=np.where(y[q]<0,p,w[q]);return K.cv(Q,t.x[w>.9])
    oa,ob=oldcode(T),oldcode(S);M0={c:oa[c].to_numpy()[:,None]==ob[c].to_numpy()[None] for c in('c7','c4','c2','c3')};ph=.3
    for rd in range(rounds):
        cnt=[]
        for c in CAT:
            M=N.copy()
            for d in CAT:
                if d==c:continue
                if rd==0:
                    if d in M0:M&=M0[d]
                else:M&=L[d][A[d][:,None],B[d][None]]>1.
            r,n,tab=est(M,c,ph if rd==0 else .1);L[c]=r;cnt.append(n)
    _c[T,S]=L;_c[T,S,'n']=cnt;return L
def feats(T,X,cut=None,bs=1500):
    info(T);x=code(T,X);n=len(X);O=[];G=lambda v,t=torch.float32:torch.tensor(np.asarray(v),device=dv,dtype=t)
    if cut is None:
        t=read_table(T);h=np.load('scratch/donorlink/cutA.npz')[T][:len(t.x.columns)]>0;oc=list(t.num)+list(t.cat);sd={c:bool(h[oc.index(c)]) for c in t.x.columns};cut={k:sd[c] for k,c in COL[T].items()};cut['e']=cut['e1']
    tot=[]
    for S in COL:
        if S==T:continue
        L=lrs(T,S);b=info(S);z=b['X'];w=G(b['w']);W=w.sum();num=[c for c in('n1','n2') if c in x and c in z];LL={c:G(np.log(L[c])) for c in CAT};out=[];ref={}
        for c in num:
            v=np.sort(z[c]);m=len(v);t_=tol(T,S) if c=='n1' else .1;xx=x[c];cn=np.searchsorted(v,xx+t_)-np.searchsorted(v,xx-t_);i=np.clip(np.searchsorted(v,xx),20,m-20);wd=np.maximum(v[np.minimum(i+20,m-1)]-v[np.maximum(i-20,0)],1.);dens=40/m/wd*(1. if c=='n1' else 1.);p=np.maximum(np.maximum(np.minimum(dens,.5),(cn-2)/m),.3/m);rk=lambda q:(np.searchsorted(v,q,'left')+np.searchsorted(v,q,'right'))/2/m;ref[c]=(G(xx),G(z[c]),t_,G(np.log(p)),G(rk(xx)),G(rk(z[c])))
        zi={c:G(z[c],torch.long) for c in CAT};xi={c:G(x[c],torch.long) for c in CAT}
        for s in range(0,n,bs):
            e=slice(s,s+bs);C={c:LL[c][xi[c][e]][:,zi[c]] for c in CAT};EQ={};NM={};K1={}
            for c in num:u,v,t_,lp,ru,rv=ref[c];eq=(u[e][:,None]-v[None]).abs()<=t_;EQ[c]=eq;NM[c]=torch.where(eq,-lp[e][:,None],-7. if c=='n1' else -4.);K1[c]=torch.where((ru[e][:,None]-rv[None]).abs()<=.055,2.2,-4.);K1[c]=torch.where(eq,torch.maximum(K1[c],torch.minimum(-lp[e][:,None],torch.tensor(2.2,device=dv))),K1[c])
            ex=torch.ones((len(xi['c7'][e]),len(w)),dtype=torch.bool,device=dv)
            for c in num:ex&=EQ[c]
            nn=ex.clone();mm=sum((C[c]<=0).to(torch.int8) for c in CAT)
            lw=torch.log(w+1e-6);A=sum(C.values())+sum(NM.values())+lw;top=A.topk(2,1).values;full=(nn&(mm==0)).float()*w;k1=sum(torch.log(.83*C[c].exp()+.17) for c in CAT)+sum(K1.values())+lw;cl=torch.log
            o=[cl(.02+(full*C['e'].exp()).sum(1)),cl(.02+full.sum(1)),torch.logsumexp(A,1)-cl(W),top[:,0],top[:,1],torch.logsumexp(k1,1)-cl(W),k1.max(1).values]
            for side in(True,False):
                ks=[c for c in list(CAT)+num if cut[c]==side]
                if ks:h=sum(C[c] if c in C else NM[c] for c in ks)+lw;o.append(torch.logsumexp(h,1)-cl(W))
                else:o.append(torch.zeros(len(ex),device=dv))
            near=(ref['n1'][4][e][:,None]-ref['n1'][5][None]).abs()<=.05;o+=[cl(.05+((mm==0)&near).float()@w),cl(.05+(nn&(mm==1)).float()@w)];n1c=EQ['n1'].float()@w;o+=[cl(.3+n1c)-cl(.3+ref['n1'][3][e].exp()*W),(torch.where(EQ['n1'],(len(CAT)-mm).float()+(EQ['n2'].float() if 'n2' in num else 0.),-1.)).max(1).values]
            out.append(torch.stack(o,1))
        O.append(torch.cat(out).cpu().numpy())
    a,b=O;J=np.column_stack([np.logaddexp(a[:,2],b[:,2]),np.log(np.exp(a[:,0])+np.exp(b[:,0])),np.logaddexp(a[:,5],b[:,5])]);return np.hstack([a,b,J]).astype('f4')
NAMES=['twins*e','twins','soft','best','second','g1 sum','g1 best','block A','block B','near','one off','n1 lift','overlap']
if __name__=='__main__':
    t0=time.time()
    if sys.argv[1]=='check':
        for T in COL:
            t=read_table(T);y=np.asarray(t.y);s=split(t);F=feats(T,t.x);
            for S in COL:
                if S!=T:print(T,S,'one-to-one partners per category',_c[T,S,'n'])
            q=np.zeros(len(y),bool);q[np.asarray(s.query)]=True;from scratch.donorlink.cbase import index
            p=np.zeros(len(y));p[np.asarray(s.query)]=np.load(PF)['PO'][index[list(TABLES).index(T)]][:,0];hold=q&(y==0);groups=[('visible',(y==0)&~q),('hold-out',hold),('test p>.8',(y<0)&(p>.8)),('test p<.2',(y<0)&(p<.2)),('labelled syn',y>0)]
            for nm,m in groups:print(f'  {T} {nm:12s} {m.sum():5d}','share with a full twin %.3f %.3f either %.3f |'%((F[m,1]>np.log(.5)).mean(),(F[m,14]>np.log(.5)).mean(),((F[m,1]>np.log(.5))|(F[m,14]>np.log(.5))).mean()),'means',np.round(F[m].mean(0),2).tolist())
        print(f'{time.time()-t0:.0f}s');sys.exit()
    T=sys.argv[1];D=Path(os.environ.get('LKDIR','scratch/links/lk'));D.mkdir(exist_ok=True)
    for N in sys.argv[2].split(','):
        f=D/f'z{N}_{T}.npy'
        if f.exists():continue
        X=pd.read_parquet(f'scratch/links/raw/z{N}_{T}.parquet');F=feats(T,X);np.save(f.with_suffix('.tmp.npy'),F.astype('f2'));f.with_suffix('.tmp.npy').replace(f);g=X['__g'].to_numpy();tw=(F[:,1]>np.log(.5))|(F[:,14]>np.log(.5));print(T,N,F.shape,f'{time.time()-t0:.0f}s | rows with a full twin','real %.3f'%tw[g==0].mean(),' '.join(f'G{k} {tw[g==k].mean():.3f}' for k in range(1,10)),flush=True)
