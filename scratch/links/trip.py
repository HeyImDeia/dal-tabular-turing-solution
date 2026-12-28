"""Exact relations between three number columns: t = a + b u + c v (linear) or t = a + b u + c v + d u v (product / quotient with unknown zero points), within the rounding error of the decimal grids. Fitted on the training reals (robust fit, bilin.py), kept when the share of rows within rounding is far above the share expected from the residuals next to it and above every pair relation of the same columns.
Inputs per relation: signed residual in rounding units (clipped), log ratio (within rounding or not); plus sum of the log ratios.
usage: trip.py fit T,T|all [jobs] -> scratch/links/trip/<T>.pkl ; trip.py check T,T N ; trip.py OUTDIR T,T|all N,N [threads] -> OUTDIR/z<N>_<T>.npy"""
import sys,pickle,time,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from itertools import combinations
from src.data import TABLES
from scratch.links.lines import snap
from scratch.links.bilin import fit
from scratch.links.pairf import ref
def des(U,W,k):return np.c_[np.ones(len(U)),U,W,U*W][:,:k]
def err(x,U,W,ta,tu,tv):
    d=x[3] if len(x)>3 else 0.;return ta+np.abs(x[1]+d*W)*tu+np.abs(x[2]+d*U)*tv
def work(T,top=8):
    t,y,r,q=ref(T);X=t.x[r];C=[c for c in t.num if X[c].nunique()>12];S={c:snap(T,c,X[c]) for c in C};V={c:S[c][0] for c in C};tol={c:S[c][1] for c in C};n=len(X);i=np.random.default_rng(0).permutation(n)[:900];mo={};o=[]
    for c in C:
        u,k=np.unique(np.round(V[c],5),return_counts=True);mo[c]=np.abs(V[c]-u[k.argmax()])>1e-4 if k.max()>.05*n else np.ones(n,bool)
    # best line of a pair, to require a gain over pairs
    L={};f=Path(f'scratch/links/lines/{T}.pkl')
    if f.exists():
        for d in pickle.load(open(f,'rb')):L[frozenset((d['a'],d['b']))]=max([l[2] for l in d['lines']]+[0])
    for a in C:
        for u,v in combinations([c for c in C if c!=a],2):
            m=mo[a]&mo[u]&mo[v];j=i[m[i]]
            if len(j)<150:continue
            pb=max(L.get(frozenset(z),0) for z in((a,u),(a,v),(u,v)))
            for k in(3,4):
                A=des(V[u],V[v],k);x,_=fit(A[j],V[a][j]);R=np.abs(V[a]-A@x);e=err(x,V[u],V[v],tol[a],tol[u],tol[v]);R,e=R[m],e[m]
                # a coefficient that does not matter means a pair relation
                if min(abs(x[1])*V[u][m].std(),abs(x[2])*V[v][m].std())<20*tol[a] and k==3:continue
                h=(R<=1.3*e).mean();w=(R<=13*e).mean();ch=max((w-h)/9,1e-4)
                if h>.12 and h>4*ch and h>pb+.08:o.append(dict(a=a,u=u,v=v,k=k,x=x,h=h,ch=ch,gain=h*np.log(h/ch)-1,ta=tol[a],tu=tol[u],tv=tol[v],cover=m.mean()))
    o.sort(key=lambda d:-(d['gain']+(.15 if d['k']==3 else 0)));K=[];seen={}
    for d in o:
        s=frozenset((d['a'],d['u'],d['v']))
        # the same three columns only once per kind of relation; every column at most in 4 relations
        if s in seen or max([sum(c in (z['a'],z['u'],z['v']) for z in K) for c in s])>=4:continue
        # the third column must matter: compare with the best line / curve of two columns
        m=mo[d['a']]&mo[d['u']]&mo[d['v']];j=i[m[i]];y_=V[d['a']];h2=0
        for c in(d['u'],d['v']):
            B=np.c_[np.ones(n),V[c],V[c]**2];x2,_=fit(B[j],y_[j]);h2=max(h2,(np.abs(y_-B@x2)<=1.3*(d['ta']+np.abs(x2[1]+2*x2[2]*V[c])*tol[c]))[m].mean())
        if d['h']<h2+.1:continue
        seen[s]=1;K.append(d)
        if len(K)>=top:break
    D=Path('scratch/links/trip');D.mkdir(exist_ok=True);pickle.dump(K,open(D/f'{T}.pkl','wb'));return T,K
def feats(T,K,X):
    if not K:return None
    V={};o=[];S=0
    for d in K:
        for c in(d['a'],d['u'],d['v']):
            if c not in V:V[c]=snap(T,c,X[c])[0]
        A=des(V[d['u']],V[d['v']],d['k']);R=V[d['a']]-A@d['x'];e=err(d['x'],V[d['u']],V[d['v']],d['ta'],d['tu'],d['tv']);z=R/e;l=np.where(np.abs(z)<=1.3,np.log(d['h']/d['ch']),np.log((1-min(d['h'],.999))/(1-d['ch'])));S=S+l;o+=[np.clip(z,-40,40),l]
    return np.column_stack(o+[S])
def table(T):f=Path(f'scratch/links/trip/{T}.pkl');return pickle.load(open(f,'rb')) if f.exists() else []
if __name__=='__main__':
    from joblib import Parallel,delayed
    TS=TABLES if sys.argv[2]=='all' else sys.argv[2].split(',')
    if sys.argv[1]=='fit':
        for T,K in Parallel(n_jobs=int(sys.argv[3]) if len(sys.argv)>3 else 3)(delayed(work)(T) for T in TS):
            print(T,len(K),'relations |',' ; '.join(f"{d['a']} ~ {d['u']}{'x' if d['k']==4 else '+'}{d['v']} {d['h']:.2f} (chance {d['ch']:.3f})" for d in K),flush=True)
        sys.exit()
    from scratch.donorlink import rawrows
    au=lambda a,b:(lambda r:(r[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(pd.Series(np.r_[a,b]).rank().to_numpy())
    if sys.argv[1]=='check':
        N=int(sys.argv[3])
        for T in TS:
            K=table(T)
            if not K:continue
            t,y,r,q=ref(T);X=pd.concat(rawrows.rows(T,N),ignore_index=True);g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{k}.npz',allow_pickle=True)['g'].astype(int) for k in range(4)]);F=feats(T,K,X)[:,-1];U=feats(T,K,t.x[q&(y==0)])[:,-1];print(T,len(K),'relations, sum of log ratios: hold-out reals above G1..G9',' '.join(f'{au(U,F[g==k]):.3f}' if (g==k).any() else '.' for k in range(1,10)),'| cached reals',f'{au(U,F[g==0]):.3f}',flush=True)
        sys.exit()
    O=Path(sys.argv[1]);O.mkdir(exist_ok=True,parents=True);t0=time.time();NS=sys.argv[3].split(',')
    def one(T,N):
        f=O/f'z{N}_{T}.npy';K=table(T)
        if f.exists() or not K:return
        F=np.concatenate([feats(T,K,x) for x in rawrows.rows(T,int(N))]);np.save(f.with_suffix('.tmp.npy'),F.astype('f2'));f.with_suffix('.tmp.npy').replace(f);return f'{T} {N} {F.shape} {time.time()-t0:.0f}s'
    for o in Parallel(n_jobs=int(sys.argv[4]) if len(sys.argv)>4 else 4)(delayed(one)(T,N) for T in TS for N in NS):
        if o:print(o,flush=True)
