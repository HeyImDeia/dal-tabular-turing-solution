"""Inputs from the exact relations found by powr.py (a = a0 + beta (b - b0) f(count)): signed residual in rounding units (clipped) and log ratio (within rounding or not) per relation, their sum. One relation per set of three columns, at most eight per table; every relation needs a gain of at least .1 nats per row.
usage: powin.py show T,T|all ; powin.py check T,T N ; powin.py OUTDIR T,T|all N,N [threads] -> OUTDIR/z<N>_<T>.npy"""
import sys,pickle,time,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from src.data import TABLES
from scratch.links.hid3 import *
from scratch.links.lines import snap
from scratch.links.powr import FS
def table2(T,top=8):
    f=Path(f'scratch/links/powr/{T}.pkl')
    if not f.exists():return None
    d=pickle.load(open(f,'rb'));K=[];seen=set()
    for g,a,b,c,fn,j,h,ch,h0,x,cov in sorted(d['rel'],key=lambda z:-(z[10]*(z[6]*np.log(z[6]/z[7])+(1-z[6])*np.log(max(1-z[6],1e-3)/(1-z[7]))))):
        gain=cov*(h*np.log(h/ch)+(1-h)*np.log(max(1-h,1e-3)/(1-ch)))
        s=frozenset((a,b,c))
        if s in seen or gain<.1 or h<max(.15,h0+.1):continue
        # the second column must matter: otherwise the relation only says that a is a function of the count
        seen.add(s);K.append(dict(a=a,b=b,c=c,f=fn,j=j,h=min(h,.999),ch=ch,x=np.array(x),gain=gain))
        if len(K)>=top:break
    return dict(rel=K,cnt=d['cnt']) if K else None
def feats2(T,E,X):
    D=table(T);G={};V={};o=[];S=0
    def cnt(c):
        if c not in G:
            if c[0]=='n':g,M=D['groups'][int(c[1:])];L,_,B,_,_=run(T,X,g,M);G[c]=np.where(np.log(L)>2.5,B,0).astype(float)
            else:G[c]=(codes(T,c,X[c])-E['cnt'][c]).astype(float)
        return G[c]
    def val(c):
        if c not in V:V[c]=snap(T,c,X[c])
        return V[c]
    for r in E['rel']:
        n=cnt(r['c']);v=n+r['j'];ok=(v>0)&((n>0) if r['c'][0]=='n' else True);(a,ta),(b,tb)=val(r['a']),(val(r['b']) if r['b'] else (0.,0.));F=FS[r['f']](np.where(ok,v,1.));R=a-(r['x'][0]+r['x'][1]*F+r['x'][2]*b*F);e=ta+np.abs(r['x'][2]*F)*tb;z=np.where(ok,R/e,0);l=np.where(ok,np.where(np.abs(z)<=1.25,np.log(r['h']/r['ch']),np.log((1-r['h'])/(1-r['ch']))),0);S=S+l;o+=[np.clip(z,-40,40),l]
    return np.column_stack(o+[S])
if __name__=='__main__':
    from joblib import Parallel,delayed
    TS=TABLES if sys.argv[2]=='all' else sys.argv[2].split(',')
    if sys.argv[1]=='show':
        for T in TS:
            E=table2(T)
            if E:print(T,' ; '.join(f"{r['a']} ~ {r['b'] or '1'}*{r['f']}({r['c']}{r['j']:+d}) {r['h']:.2f}/{r['ch']:.3f}" for r in E['rel']),flush=True)
        sys.exit()
    from scratch.donorlink import rawrows
    au=lambda a,b:(lambda r:(r[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(pd.Series(np.r_[a,b]).rank().to_numpy())
    if sys.argv[1]=='check':
        N=int(sys.argv[3])
        for T in TS:
            E=table2(T)
            if not E:continue
            t,y,r,q=ref(T);X=pd.concat(rawrows.rows(T,N),ignore_index=True);g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{k}.npz',allow_pickle=True)['g'].astype(int) for k in range(4)]);F=feats2(T,E,X)[:,-1];U=feats2(T,E,t.x[q&(y==0)])[:,-1];print(T,len(E['rel']),'relations, sum of log ratios: hold-out reals above G1..G9',' '.join(f'{au(U,F[g==k]):.3f}' if (g==k).any() else '.' for k in range(1,10)),'| cached reals',f'{au(U,F[g==0]):.3f}',flush=True)
        sys.exit()
    O=Path(sys.argv[1]);O.mkdir(exist_ok=True,parents=True);t0=time.time();NS=sys.argv[3].split(',')
    def one(T,N):
        f=O/f'z{N}_{T}.npy';E=table2(T)
        if f.exists() or not E:return
        F=np.concatenate([feats2(T,E,x) for x in rawrows.rows(T,int(N))]);np.save(f.with_suffix('.tmp.npy'),F.astype('f2'));f.with_suffix('.tmp.npy').replace(f);return f'{T} {N} {F.shape} {time.time()-t0:.0f}s'
    for o in Parallel(n_jobs=int(sys.argv[4]) if len(sys.argv)>4 else 4)(delayed(one)(T,N) for T in TS for N in NS):
        if o:print(o,flush=True)
