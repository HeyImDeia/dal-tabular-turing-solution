"""Hidden group sizes, final form. A fraction column is x = whole / f(n) on its exact decimal grid (period P steps, zero m). Groups of columns that share n are built from the training reals:
start from the pairs of hidn.py / hidg.py, then every other column is tried with functions of n (n + o, 2n, 4n, 12n, n(n-1) ..; candidates for all zero points at once by fftzero.test). A column stays when the log likelihood ratio on held-out reals rises by more than GAIN per row.
Model of a row: L = p0 + sum_n p(n) prod_c [ s_c (P_c / f_c(n)) whole_c(n) + 1 - s_c ];  p(n), p0 and the shares s_c are fitted by EM.
Inputs per group: log L, coupling (log L minus the sum of the separate columns), number of columns that are whole at the best n, posterior mean of log n; per column of the group its log ratio given the other columns and its whole number; per single fraction column log L and mean of log n.
usage: hid3.py fit T,T|all [jobs] -> scratch/links/hid3/<T>.pkl ; hid3.py check T,T N ; hid3.py OUTDIR T,T|all N,N [threads] -> OUTDIR/z<N>_<T>.npy"""
import sys,pickle,time,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from numba import njit
from src.data import TABLES
from scratch.links.unit3 import codes
from scratch.links.pairf import ref
from scratch.links.fftzero import test,FN
NM=1500;GAIN=.12;N1=np.arange(1,NM+1)
FF=dict(FN);
for o in range(-3,4):FF[f'n{o:+d}']=(lambda o:lambda n:n+o)(o)
def fv(names):return np.stack([np.maximum(FF[f](N1.astype(np.int64)),0) for f in names]).astype(np.int64)
@njit(nogil=True)
def like(Z,P,F,s,pr,p0,post,rs,cond):
    """Z rows x columns residues, F columns x n values of f_c(n); returns L, mean log n, best n, whole columns at the best n; adds posteriors to post (n), rs (share whole per column); cond: log ratio of every column given the others"""
    R,C=Z.shape;N=len(pr);L=np.zeros(R);E=np.zeros(R);B=np.zeros(R);W=np.zeros(R);w=np.zeros(N);q=np.zeros(C);on=np.zeros((N,C));H=np.zeros((R,C)) if cond else np.zeros((1,C));sm=np.zeros(C);mi=np.zeros(C)
    for c in range(C):mi[c]=1-s[c]
    for i in range(R):
        S=p0;e=0.;b=0.;bn=0;sm[:]=p0
        for j in range(N):
            v=pr[j]
            if v<=0:w[j]=0;continue
            for c in range(C):
                f=F[c,j]
                if f<1:v=0;break
                if f>=P[c]:q[c]=1.;on[j,c]=0;continue
                r=(Z[i,c]*f)%P[c]
                if 2*min(r,P[c]-r)<=f:q[c]=s[c]*P[c]/f+mi[c];on[j,c]=s[c]*P[c]/f/q[c]
                else:q[c]=mi[c];on[j,c]=0
                v*=q[c]
                if v==0:break
            w[j]=v
            if v>0:
                S+=v;e+=v*np.log(j+1.)
                if v>b:b=v;bn=j+1
                if cond:
                    for c in range(C):sm[c]+=v/q[c]
        L[i]=S;E[i]=e/S;B[i]=bn
        if bn>0:
            t=0
            for c in range(C):t+=on[bn-1,c]>0
            W[i]=t
        if cond:
            for c in range(C):H[i,c]=np.log(S/sm[c]) if sm[c]>0 else 12.
        for j in range(N):
            if w[j]>0:
                u=w[j]/S;post[j]+=u
                for c in range(C):rs[c]+=u*on[j,c]
        post[N]+=p0/S
    return L,E,B,W,H
LO=np.searchsorted(N1,N1/1.25,'left');HI=np.searchsorted(N1,N1*1.25,'right')
def fit(Z,P,F,it=20):
    C=len(P);pr=.8/N1;pr/=pr.sum()/.8;p0=.2;s=np.full(C,.9 if C>1 else 1.)
    for k in range(it):
        post=np.zeros(NM+1);rs=np.zeros(C);like(Z,P,F,s,pr,p0,post,rs,False);q=post[:-1];n0=max(q.sum(),1)
        if C>1:s=np.clip((rs+1)/(n0+2),.05,.995)
        p0=max(post[-1],1)/(post.sum()+1);cs=np.r_[0,np.cumsum(q)];sm=(cs[HI]-cs[LO])/(HI-LO);a=q*np.minimum(1,q/(q+3))+sm*3/(q+3)+1e-6;pr=a/a.sum()*(1-p0)
    return pr,p0,s
def res(T,X,g):return np.column_stack([(codes(T,c,X[c])-m)%P for c,P,m,f in g]).astype(np.int64),np.array([x[1] for x in g],np.int64),fv([x[3] for x in g])
def run(T,X,g,M,cond=False):
    Z,P,F=res(T,X,g);return like(Z,P,F,M[2],M[0],M[1],np.zeros(NM+1),np.zeros(len(g)),cond)
def ftab(T):
    """builds the groups of a table from its training reals"""
    H=Path(f'scratch/links/hidg/{T}.pkl')
    if not H.exists():return T,dict(single=[],groups=[]),[]
    H=pickle.load(open(H,'rb'));t,y,r,q=ref(T);R0=t.x[r].reset_index(drop=True);R=R0.sample(min(len(R0),1500),random_state=0).reset_index(drop=True);n=len(R);fo=np.random.default_rng(0).integers(0,2,n);mem={};C=H['cols']
    def ll(g):
        g=tuple(sorted(g))
        if g not in mem:
            l=np.zeros(n)
            for k in(0,1):l[fo==k]=np.log(run(T,R[fo==k],g,fit(*res(T,R[fo!=k],g),it=10))[0])
            mem[g]=l.mean()
        return mem[g]
    S1={c:max(ll(((c,P,m,'n+0'),)),0) for c,(P,m) in C.items()};G=[];say=[]
    for g in H['groups']:
        g=[(c,)+tuple(C[c])+(f'n{o:+d}',) for c,o in g]
        while True:
            Z,P,F=res(T,R,g);M=fit(Z,P,F,12);L,E,B,W,_=like(Z,P,F,M[2],M[0],M[1],np.zeros(NM+1),np.zeros(len(g)),False);nn=np.where(np.log(L)>2,B,0).astype(int);b=None;l0=ll(g)
            for c in t.num:
                if c in [x[0] for x in g] or any(c in [x[0] for x in h] for h in G):continue
                k=codes(T,c,R[c])
                if k is None or np.ptp(k)<100:continue
                K=[x for x in test(k,nn,jmax=7) if x[0]>.06];K=[(c,x[4],x[5],x[3]) for x in K]
                for c2,(P2,m2) in C.items():
                    if c2==c:K+=[(c,P2,m2,f) for f in('n+0','n-1','n+1')]
                for x in K:
                    d=ll(g+[x])-l0-S1.get(c,0)
                    if b is None or d>b[0]:b=(d,x)
            if b is None or b[0]<GAIN or len(g)>=8:break
            g.append(b[1]);say.append(f'   {T} + {b[1]} gain {b[0]:.2f}')
        G.append(g)
    D=dict(single=[],groups=[])
    for c,(P,m) in C.items():
        if S1[c]>.15:g=[(c,P,m,'n+0')];D['single'].append((g,fit(*res(T,R0,g))))
    for g in G:M=fit(*res(T,R0,g));D['groups'].append((g,M));say.append(f"{T} group {[(x[0],x[1],x[3]) for x in g]} shares {np.round(M[2],2).tolist()} rest {M[1]:.2f} | held-out log ratio {ll(g):.2f}, separate {sum(S1.get(x[0],0) for x in g):.2f}")
    if D['single']:say.append(f'{T} single '+' '.join(f"{g[0][0]} {S1[g[0][0]]:.2f}" for g,M in D['single']))
    O=Path('scratch/links/hid3');O.mkdir(exist_ok=True);pickle.dump(D,open(O/f'{T}.pkl','wb'));return T,D,say
_k={}
def kmin(T,c):
    """smallest code of a column among the training reals"""
    if (T,c) not in _k:t,y,r,q=ref(T);_k[T,c]=int(codes(T,c,t.x[c][r]).min())
    return _k[T,c]
def whole(T,X,x,n):
    """the whole number of column x = (c, P, m, f) for group size n; the raw zero is taken as the last possible one below the smallest value"""
    c,P,m,f=x;j=-((kmin(T,c)-m)//P);v=FF[f](np.maximum(n,1).astype(np.int64));return np.round((codes(T,c,X[c])-m+j*P)*v/P)
def feats(T,D,X,names=False):
    o=[];nm=[];S={}
    for g,M in D['single']:L,E,B,W,_=run(T,X,g,M);c=g[0][0];S[c]=np.log(L);o+=[S[c],E];nm+=[c+' ratio',c+' log n']
    for i,(g,M) in enumerate(D['groups']):
        L,E,B,W,H=run(T,X,g,M,True);l=np.log(L);o+=[l,l-sum(S.get(x[0],0) for x in g),W,E]+[H[:,k] for k in range(len(g))];n=np.where(l>2.5,B,0);o+=[np.where(n>0,np.clip(whole(T,X,x,n),-1,6e4),-1) for x in g];nm+=[f'group{i} ratio',f'group{i} coupling',f'group{i} whole',f'group{i} log n']+[f'group{i} {x[0]} given rest' for x in g]+[f'group{i} {x[0]} log n whole number' for x in g]
    if not o:return (None,[]) if names else None
    o=np.column_stack(o);return (o,nm) if names else o
def table(T):return pickle.load(open(f'scratch/links/hid3/{T}.pkl','rb')) if Path(f'scratch/links/hid3/{T}.pkl').exists() else dict(single=[],groups=[])
if __name__=='__main__':
    from joblib import Parallel,delayed
    TS=TABLES if sys.argv[2]=='all' else sys.argv[2].split(',')
    if sys.argv[1]=='fit':
        for T,D,say in Parallel(n_jobs=int(sys.argv[3]) if len(sys.argv)>3 else 3)(delayed(ftab)(T) for T in TS):
            if say:print('\n'.join(say),flush=True)
        sys.exit()
    from scratch.donorlink import rawrows
    au=lambda a,b:(lambda r:(r[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(pd.Series(np.r_[a,b]).rank().to_numpy())
    if sys.argv[1]=='check':
        N=int(sys.argv[3])
        for T in TS:
            t,y,r,q=ref(T);D=table(T);X=pd.concat(rawrows.rows(T,N),ignore_index=True);g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{k}.npz',allow_pickle=True)['g'].astype(int) for k in range(4)]);F,nm=feats(T,D,X,True)
            if F is None:continue
            U=feats(T,D,t.x[q&(y==0)])
            for j,n in enumerate(nm):
                if n.endswith('log n'):continue
                print(f'{T} {n:26s} hold-out reals above G1..G9',' '.join(f'{au(U[:,j],F[g==k,j]):.3f}' if (g==k).any() else '.' for k in range(1,10)),'| cached reals',f'{au(U[:,j],F[g==0,j]):.3f}',flush=True)
        sys.exit()
    O=Path(sys.argv[1]);O.mkdir(exist_ok=True,parents=True);t0=time.time();NS=sys.argv[3].split(',')
    def one(T,N):
        f=O/f'z{N}_{T}.npy';D=table(T)
        if f.exists() or not(D['single'] or D['groups']):return
        F=np.concatenate([feats(T,D,x) for x in rawrows.rows(T,int(N))]);np.save(f.with_suffix('.tmp.npy'),F.astype('f2'));f.with_suffix('.tmp.npy').replace(f);return f'{T} {N} {F.shape} {time.time()-t0:.0f}s'
    for o in Parallel(n_jobs=int(sys.argv[4]) if len(sys.argv)>4 else 4)(delayed(one)(T,N) for T in TS for N in NS):
        if o:print(o,flush=True)
