"""Lookup evidence: when a row shares the exact value of column(s) B with a visible real, does it also share the value of column a? In real rows some columns repeat together (attributes of the same item, columns computed from the same small sample); rows assembled from several sources break this.
rels(t, ref): relations (a | B), B one or two columns, chosen on the reference reals by the information they give about 'same record' vs 'independent columns'.
look(t, ref, A, x, rel): for every relation the log ratio of the value's frequency among lookup rows with the same B to its overall frequency (0 = no lookup row shares B). A must not contain the rows of x."""
import itertools,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from src.features.lattice import estimate
from scratch.donorlink.tiemine import ties
_R={};_G={}
def coder(t,ref):
    """per column a function frame -> integer code (exact value on the grid; -1 when off the grid)"""
    if t.name in _G:return _G[t.name]
    o={}
    for c in t.num:
        v=t.x[c].to_numpy(float)[ref];g=estimate(v)
        if g.support>=.95:o[c]=lambda x,g=g,c=c:(lambda d,r:np.where(r>.8,-1-np.arange(len(d))-10**12,d.astype(np.int64)+10**9))(*g.decode(x[c].to_numpy(float)))
        else:o[c]=lambda x,c=c:np.round(x[c].to_numpy(float)*1e6).astype(np.int64)
    for c in t.cat:
        lv={w:i for i,w in enumerate(sorted(t.x[c].astype(str).unique()))};o[c]=lambda x,c=c,lv=lv:np.array([lv.get(w,-7) for w in x[c].astype(str)],np.int64)
    _G[t.name]=o;return o
def rels(t,ref,kmax=14,per=2):
    if t.name in _R:return _R[t.name]
    C=coder(t,ref);X=t.x.iloc[ref];V={c:np.unique(f(X),return_inverse=True)[1].astype(np.int64) for c,f in C.items()};N=len(ref);nl={c:v.max()+1 for c,v in V.items()};A=list(V);F={c:np.bincount(v)/N for c,v in V.items()};out=[]
    z0=np.zeros(N,np.int64);T0={a:(lambda h:h[0]/h[1])(ties(V[a],z0)) for a in A}
    def score(a,j):
        """row level: coverage, hit rate with lookup, expected hit rate if independent"""
        _,g=np.unique(j,return_inverse=True);m=np.bincount(g)[g]-1;_,k=np.unique(g.astype(np.int64)*nl[a]+V[a],return_inverse=True);h=np.bincount(k)[k]-1;u=m>0
        if u.sum()<12:return 0,0,0,0
        q=F[a][V[a][u]];p0=float(np.mean(1-(1-q)**m[u]));r=float((h[u]>0).mean());r=min(max(r,1e-3),1-1e-3);p0=min(max(p0,1e-4),1-1e-3);return u.mean()*(r*np.log(r/p0)+(1-r)*np.log((1-r)/(1-p0))),u.mean(),r,p0
    single={}
    for a in A:
        if nl[a]<12:continue
        for b in A:
            if a!=b and nl[b]>=8:
                h,tot=ties(V[a],V[b])
                if tot>=20 and h/tot>2.5*T0[a]+.002:
                    i,cv,r,p0=score(a,V[b])
                    if r>1.6*p0 and i>.01:single[a,b]=i;out.append((i,a,(b,),round(cv,3),round(r,3),round(p0,4)))
    num=[a for a in A if nl[a]>=12]
    for a in num:
        for b,c in itertools.combinations([q for q in A if q!=a and nl[q]>=4],2):
            j=V[b]*nl[c]+V[c];h,tot=ties(V[a],j)
            if tot>=20 and h>=8 and h/tot>.05+2.5*T0[a]:
                i,cv,r,p0=score(a,j)
                if r>1.6*p0 and i>1.3*max(single.get((a,b),0),single.get((a,c),0))+.02:out.append((.9*i,a,(b,c),round(cv,3),round(r,3),round(p0,4)))
    out.sort(reverse=True);L=[];cnt={};seen=set()
    for z in out:
        k=frozenset((z[1],)+z[2])
        if cnt.get(z[1],0)>=per or k in seen:continue
        L.append(z);seen.add(k);cnt[z[1]]=cnt.get(z[1],0)+1
        if len(L)>=kmax:break
    _R[t.name]=L;return L
def look(t,ref,A,x,rel=None):
    rel=rels(t,ref) if rel is None else rel;C=coder(t,ref);o={}
    if not rel:return pd.DataFrame(index=x.index)
    need={c for z in rel for c in (z[1],)+z[2]};VA={c:C[c](A) for c in need};VX={c:C[c](x) for c in need};N=len(A)
    for i,a,B,*_ in rel:
        ka=pd.MultiIndex.from_arrays([VA[c] for c in B]) if len(B)>1 else pd.Index(VA[B[0]]);kx=pd.MultiIndex.from_arrays([VX[c] for c in B]) if len(B)>1 else pd.Index(VX[B[0]]);u=ka.unique();ga,gx=u.get_indexer(ka),u.get_indexer(kx);m=np.where(gx>=0,np.bincount(ga,minlength=len(u))[gx],0).astype(float)
        ua=pd.Index(VA[a]).unique();ca,cx=ua.get_indexer(VA[a]),ua.get_indexer(VX[a]);f=np.where(cx>=0,np.bincount(ca,minlength=len(ua))[cx],0).astype(float);w=len(ua)+1;s,ct=np.unique(ga.astype(np.int64)*w+ca,return_counts=True);kq=gx.astype(np.int64)*w+cx;p=np.searchsorted(s,kq).clip(0,len(s)-1);h=np.where((gx>=0)&(cx>=0)&(s[p]==kq),ct[p],0).astype(float);q=(f+.5)/(N+1);v=np.log((h+.3*q)/(m+.3)/q);o['k_'+a+'_'+'_'.join(B)]=np.where(m>0,np.clip(v,-4,8),0.)
    d=pd.DataFrame(o,index=x.index);d['k_sum']=d.sum(1).clip(-25,60);d['k_neg']=(d.iloc[:,:-1]<-1).sum(1).astype(float);return d
if __name__=='__main__':
    import sys
    from joblib import Parallel,delayed
    from src.data import TABLES,read_table
    from src.split import split
    from scratch.donorlink.lookf import rels as R_
    def one(n):
        t=read_table(n);return n,R_(t,np.sort(split(t).ref))
    for n,L in Parallel(n_jobs=10)(delayed(one)(n) for n in (sys.argv[1].split(',') if len(sys.argv)>1 else TABLES)):print(n,f'info {sum(z[0] for z in L):.2f}','; '.join(f"{a}|{','.join(B)} cov {cv} hit {r} vs {p0}" for i,a,B,cv,r,p0 in L))
