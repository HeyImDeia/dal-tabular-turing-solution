"""Copy likelihoods for T36, T23, T06 with the records of the sister tables as possible hidden parents (rows of the competition's own tables only). Records that are twins of rows in the context of the split (known real rows of the table) cannot be in the hidden sample and are left out.
Per row: log likelihood under G1 (rank noise around a record), G2 (two blocks from two records), G5 (point on the line between two neighbouring records, exact and blurred), a wide kernel as the smooth density, exact twins among the possible parents.
usage: lk5.py T N,N,.. -> scratch/links/lk5/z<N>_<T>.npy = link features (LKDIR, default scratch/links/lk) + these columns"""
import os,sys,time;import numpy as np,pandas as pd,numba as nb,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from scipy.stats import binom
from src.data import read_table
from scratch.links import lk as K
from scratch.links.pool import match
RHO=.17;K5=5
def tables(T,S):
    """probability of every level of T given the level of the twin in S: per column of T a matrix levels(T) x levels(S)"""
    a,b=K.info(T),K.info(S);L=K.lrs(T,S);ka=a['w']>.9;o={};c0=K.COL[T]
    for c in K.CAT:
        lv=a['lv'][c] if c!='e' else a['ec'];n=len(lv);pa=np.bincount(a['X'][c][ka],minlength=n+1)[:n]+.1;P=L[c][:n]*pa[:,None];P=P/np.maximum(P.sum(0),1e-9);k=np.bincount(b['X'][c],minlength=P.shape[1]);P=P**1.3;P=P/np.maximum(P.sum(0),1e-9)
        if c!='e':o[c0[c]]=(c,P)
        else:
            for j,q in enumerate(('e1','e2')):
                l=sorted({v.split('|')[j] for v in lv});M=np.zeros((len(l),P.shape[1]))
                for i,v in enumerate(lv):M[l.index(v.split('|')[j])]+=P[i]
                o[c0[q]]=('e',M)
    return o
def levels(T):
    a=K.info(T);c0=K.COL[T];o={c0[c]:a['lv'][c] for c in K.CAT if c!='e'}
    for j,q in enumerate(('e1','e2')):o[c0[q]]=sorted({v.split('|')[j] for v in a['ec']})
    return o
def candidates(T):
    """all records of the two sisters in the coordinates of T, shared ones once: numbers in grid steps, half width of the uncertainty, level probabilities, weight"""
    a=K.info(T);Lv=levels(T);cats=[c for c in read_table(T).x.columns if c in Lv];off=np.cumsum([0]+[len(Lv[c]) for c in cats]);Ss=sorted([S for S in K.COL if S!=T],key=lambda S:('n2' in K.COL[S])!=('n2' in K.COL[T]));R=[];Z=[]
    for S in Ss:
        b=K.info(S);k=np.ones(len(b['w']),bool);z=b['X']
        for S0,z0 in Z:
            for s in range(0,len(k),800):e=slice(s,s+800);k[e]&=~match(S,{c:v[e] for c,v in z.items()},S0,z0).any(1)
        z={c:v[k] for c,v in z.items()};Z.append((S,z));tb=tables(T,S);n=k.sum();PA=np.zeros((n,off[-1]),'f4')
        for i,c in enumerate(cats):q,P=tb[c];PA[:,off[i]:off[i+1]]=P[:,z[q]].T
        n1=z['n1']*K.DIV[T];h1=np.full(n,5. if K.DIV[S]<K.DIV[T] else .5);n2=z['n2'].astype(float) if 'n2' in z and 'n2' in K.COL[T] else np.full(n,np.nan);R.append(dict(S=S,z=z,n1=n1,h1=h1,n2=n2,PA=PA,w=b['w'][k]))
    return R,cats,off,Lv
def xcode(T,X,cats,Lv):
    d=K.code(T,X);n1=np.round(d['n1'].astype(float)*K.DIV[T]);n2=np.round(d['n2'].astype(float)) if 'n2' in d else np.full(len(X),np.nan);C=np.column_stack([X[c].astype(str).map({v:i for i,v in enumerate(Lv[c])}).fillna(-1).to_numpy().astype(int) for c in cats]);return n1,n2,C,d
def kern(V,m,A):
    """rank noise of G1: probability that a parent with a value in class A[i] gives value V[j]; V = distinct values, m = their masses; mixture of the uniform and the normal rule, values outside are reflected"""
    hi=np.cumsum(m);lo=hi-m;g=np.linspace(-1,1,81)
    e=np.r_[g*.0615,g*.0355*3];w=np.r_[np.full(81,.65/81),.35*np.exp(-.5*(g*3)**2)/np.exp(-.5*(g*3)**2).sum()];o=np.zeros((len(A),len(V)))
    for f in(.1,.3,.5,.7,.9):
        r=lo[A][:,None]+f*m[A][:,None]+e[None];r=np.abs(r);r=np.where(r>1,2-r,r);j=np.searchsorted(hi,r.clip(0,1-1e-9),side='right').clip(0,len(V)-1);np.add.at(o,(np.repeat(np.arange(len(A)),len(e)),j.ravel()),np.tile(w,len(A))/5)
    return o
@nb.njit(parallel=True,cache=True,fastmath=True)
def lik(xc,i1,i2,x1,x2,PA,off,pm,K1,K2,n1,h1,n2,has,w,sA,s1,s2,ix,wj,M1,M2,sd1,sd2):
    """xc codes; i1,i2 value classes; K1[a,value] noise kernels; sA column in block A"""
    n,m,k,nc=len(xc),len(PA),ix.shape[1],xc.shape[1];o=np.zeros((n,8));W=w.sum()
    for i in nb.prange(n):
        t1=tA=tB=t5=t5b=ts=tw=c5=0.;q=np.zeros((m,nc));pmx=np.zeros(nc)
        for c in range(nc):pmx[c]=pm[off[c]+xc[i,c]] if xc[i,c]>=0 else .01
        for a in range(m):
            f1=1.;fA=1.;fB=1.;fs=1.;mis=0
            for c in range(nc):
                p=PA[a,off[c]+xc[i,c]] if xc[i,c]>=0 else .01
                q[a,c]=p;f1*=.83*p+.17*pmx[c];fs*=.5*p+.5*pmx[c]
                if sA[c]:fA*=p+1e-4
                else:fB*=p+1e-4
                if p<.02:mis+=1
            u=abs(x1[i]-n1[a]);e1=1./(2*h1[a]) if u<=h1[a] else 0.;f1*=K1[a,i1[i]];fs*=np.exp(-.5*(u/sd1)**2)/sd1
            if s1:fA*=e1
            else:fB*=e1
            e2=1.
            if i2[i]>=0:
                if has[a]:e2=1. if abs(x2[i]-n2[a])<.5 else 0.;f1*=K2[a,i2[i]];fs*=np.exp(-.5*((x2[i]-n2[a])/sd2)**2)/sd2
                else:e2=M2[i2[i]];f1*=e2;fs*=e2
                if s2:fA*=e2
                else:fB*=e2
            t1+=w[a]*f1;tA+=w[a]*fA;tB+=w[a]*fB;ts+=w[a]*fs;tw+=w[a]*fA*fB
            if mis>3:continue
            for j in range(k):
                b=ix[a,j];p=1.
                for c in range(nc):
                    e=.5*q[a,c]+.5*(PA[b,off[c]+xc[i,c]] if xc[i,c]>=0 else .01);p*=e
                    if p<1e-7:break
                if p<1e-7:continue
                p*=w[a]*wj[j]*w[b];lo,hi=0.,1.;h=max(h1[a],h1[b]);v1=(n1[a]+n1[b])/2;d1=n1[b]-n1[a];g=np.exp(-.5*(x1[i]-v1)**2/(d1*d1/12+sd1*sd1/25))/np.sqrt(d1*d1/12+sd1*sd1/25)/2.5066
                l_=x1[i]-h-n1[a];r_=x1[i]+h-n1[a]
                if abs(d1)<1e-9:
                    if l_>0 or r_<0:hi=-1.
                else:
                    l_/=d1;r_/=d1
                    if l_>r_:l_,r_=r_,l_
                    lo=max(lo,l_);hi=min(hi,r_)
                if i2[i]>=0:
                    if has[a] and has[b]:
                        d2=n2[b]-n2[a];l_=x2[i]-.5-n2[a];r_=x2[i]+.5-n2[a];g*=np.exp(-.5*(x2[i]-(n2[a]+n2[b])/2)**2/(d2*d2/12+1.))/np.sqrt(d2*d2/12+1.)/2.5066
                        if abs(d2)<1e-9:
                            if l_>0 or r_<0:hi=-1.
                        else:
                            l_/=d2;r_/=d2
                            if l_>r_:l_,r_=r_,l_
                            lo=max(lo,l_);hi=min(hi,r_)
                    else:p*=M2[i2[i]];
                t5b+=p*g
                if hi>lo:t5+=p*(hi-lo)/(2*h);c5+=p
        o[i,0]=t1/W;o[i,1]=tA/W;o[i,2]=tB/W;o[i,3]=t5/W;o[i,4]=t5b/W;o[i,5]=ts/W;o[i,6]=tw/W;o[i,7]=c5/W
    return o
def rowsf(T,N):
    """raw rows, context fold and split of the cached rows (order of the caches) and the twins of every context among the candidates"""
    from scratch.donorlink import rawrows;X=rawrows.rows(T,N);from scratch.donorlink.icrows import table
    from scratch.donorlink.evadda import order
    from scratch.donorlink.igfeat import load
    from scratch.donorlink.worlds import ctx_pos
    F=[]
    for r in range(4):hg=pd.read_parquet(Path('scratch/donorlink/sim')/f'halfz{N}'/f'{T}_{r}.parquet')['__g'].to_numpy();_,sz,ok=load(T,r,[f'ig14z{N}']);od=order(sz,hg);w=od[ok[od]];p=table(T,r);F.append(p['fold'][p['nA']:][w])
    return X,F,{(r,c):ctx_pos(T,r,c) for r in range(4) for c in(0,1)}
def feats(T,X,F,ctx):
    t=read_table(T);R,cats,off,Lv=candidates(T);oc=list(t.num)+list(t.cat);from scratch.donorlink.cuts import load
    h=load(T)[:len(t.x.columns)]>0;side={c:bool(h[oc.index(c)]) for c in t.x.columns};sA=np.array([side[c] for c in cats]);s1=side[K.COL[T]['n1']];s2=side[K.COL[T]['n2']] if 'n2' in K.COL[T] else True;own=t.x[np.asarray(t.y)==0];o1,o2,oC,_=xcode(T,own,cats,Lv);pm=np.concatenate([np.bincount(oC[:,i][oC[:,i]>=0],minlength=len(Lv[c]))+.3 for i,c in enumerate(cats)]);pm=np.concatenate([pm[off[i]:off[i+1]]/pm[off[i]:off[i+1]].sum() for i in range(len(cats))])
    a1=np.r_[o1,*[r['n1'][r['h1']<1] for r in R]];a1=np.round(a1);V1,m1=np.unique(a1,return_counts=True);m1=m1/m1.sum();V2,m2=np.unique(np.r_[o2,*[r['n2'] for r in R]][~np.isnan(np.r_[o2,*[r['n2'] for r in R]])],return_counts=True) if 'n2' in K.COL[T] else (np.zeros(1),np.ones(1));m2=m2/m2.sum();cl=lambda V,v:np.abs(V[None]-v[:,None]).argmin(1);out=[]
    G=pd.Series(a1);sd1=max(.35*np.subtract(*np.quantile(a1,[.75,.25])),1.);sd2=max(.35*np.subtract(*np.quantile(V2[np.searchsorted(np.cumsum(m2),np.linspace(.01,.99,99))],[.75,.25])),1.)
    n1=np.concatenate([r['n1'] for r in R]);h1=np.concatenate([r['h1'] for r in R]);n2=np.concatenate([r['n2'] for r in R]);PA=np.concatenate([r['PA'] for r in R]);w=np.concatenate([r['w'] for r in R]);A1=cl(V1,n1);K1=kern(V1,m1,np.arange(len(V1)))[A1];K2=kern(V2,m2,np.arange(len(V2)))[cl(V2,np.nan_to_num(n2,nan=V2[0]))] if 'n2' in K.COL[T] else np.zeros((len(n1),1));info=[]
    for r in range(4):
        x1,x2,C,d=xcode(T,X[r],cats,Lv);o=np.zeros((len(x1),8));i1=cl(V1,x1);i2=cl(V2,x2) if 'n2' in K.COL[T] else np.full(len(x1),-1)
        for c in(0,1):
            z=K.code(T,t.x.iloc[ctx[r,c]]);mk=np.concatenate([match(T,z,q['S'],q['z']).any(0) for q in R]);k=np.flatnonzero(~mk);E=np.hstack([((n1[k]-n1[k].mean())/n1[k].std())[:,None],PA[k]]+([((np.nan_to_num(n2[k],nan=np.nanmean(n2[k]))-np.nanmean(n2[k]))/np.nanstd(n2[k]))[:,None]] if 'n2' in K.COL[T] else []));kk=min(int(K5/RHO*1.8),len(k)-1)
            from sklearn.neighbors import NearestNeighbors
            ix=NearestNeighbors(n_neighbors=kk+1).fit(E).kneighbors(E,return_distance=False)[:,1:];wj=np.array([RHO*binom.cdf(K5-1,j,RHO) for j in range(kk)]);wj=wj/wj.sum();e=np.flatnonzero(F[r]==c);o[e]=lik(C[e],i1[e],i2[e],x1[e],x2[e],PA[k],off,pm,K1[k],K2[k],n1[k],h1[k],np.nan_to_num(n2[k]),~np.isnan(n2[k]),w[k],sA,s1,s2,ix,wj,m1,m2,sd1,sd2);info.append((len(k),mk.sum()))
        out.append(o)
    O=np.concatenate(out);l1,lA,lB,l5,l5b,ls,lt,c5=np.log(O.T+1e-14);return np.column_stack([l1-ls,lA+lB-ls,l5-ls,l5-l5b,lt-ls,l1-l5,lA+lB-l1,l5b-ls,ls,np.log(O[:,7]/np.maximum(O[:,3],1e-14)*1e-3+1e-6),lA,lB]).astype('f4'),info
if __name__=='__main__':
    T=sys.argv[1];D=Path(os.environ.get('LK5DIR','scratch/links/lk5'));D.mkdir(exist_ok=True);B=Path(os.environ.get('LKDIR','scratch/links/lk'));t0=time.time()
    for N in map(int,sys.argv[2].split(',')):
        f=D/f'z{N}_{T}.npy'
        if f.exists():continue
        X,F,ctx=rowsf(T,N);f5,info=feats(T,X,F,ctx);g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True)['g'].astype(int) for r in range(4)]);L=np.load(B/f.name);assert len(L)==len(f5)==len(g);np.save(f.with_suffix('.tmp.npy'),np.hstack([L,f5]).astype('f2'));f.with_suffix('.tmp.npy').replace(f)
        au=lambda a,b:(lambda r:(r[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(pd.Series(np.r_[a,b]).rank().to_numpy());print(T,N,'candidates / left out',info[:2],f'{time.time()-t0:.0f}s',flush=True)
        for nm,j,q in(('G1 l1-ls',0,1),('G2 l2-ls',1,2),('G5 l5-ls',2,5),('G5 l5-l5b',3,5),('G1 l1-l5',5,1),('real twin',4,0)):print('   %-10s'%nm,'AUC of G%d against 0..9:'%q,' '.join('%.3f'%au(f5[g==q,j],f5[g==h,j]) if h!=q else '.' for h in range(10)),flush=True)
