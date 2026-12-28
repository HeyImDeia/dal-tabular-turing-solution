"""Hidden group sizes as inputs. A fraction column is x = (whole number) / (n + o) on its exact decimal grid (period P steps, zero m; found by hidn.py). For every group of columns with a common hidden n
the prior p(n) is fitted by EM on the training reals; inputs per group: log likelihood ratio (sum over n of p(n) times product of (P / n) for all columns that are whole for n, plus a rest) against random digits, the same for every column alone,
the coupling (joint minus the sum of the single ones), posterior mean of log n, best n.
usage: hid2.py show T,T ; hid2.py check T,T N ; hid2.py OUTDIR T,T N,N [threads] -> OUTDIR/z<N>_<T>.npy"""
import sys,pickle,time,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from numba import njit
from src.data import TABLES
from scratch.links.unit3 import codes
from scratch.links.pairf import ref
NM=1500
@njit(nogil=True)
def like(Z,P,O,pr,p0,post):
    """Z rows x columns residues; O offsets; returns likelihood ratio, posterior mean of log n, best n; adds the posteriors to post"""
    R,C=Z.shape;L=np.zeros(R);E=np.zeros(R);B=np.zeros(R);N=len(pr);w=np.zeros(N)
    for i in range(R):
        s=p0;e=0.;b=0.;bn=0
        for j in range(N):
            v=pr[j]
            if v<=0:w[j]=0;continue
            for c in range(C):
                n=j+1+O[c]
                if n<1:v=0;break
                r=(Z[i,c]*n)%P[c]
                if 2*min(r,P[c]-r)>n:v=0;break
                if n<P[c]:v*=P[c]/n
            w[j]=v
            if v>0:
                s+=v;e+=v*np.log(j+1.)
                if v>b:b=v;bn=j+1
        L[i]=s;E[i]=e/s;B[i]=bn
        for j in range(N):
            if w[j]>0:post[j]+=w[j]/s
        post[N]+=p0/s
    return L,E,B
def fit(Z,P,O,it=25):
    """EM for p(n), smoothed on the log scale; returns p, p0"""
    n=np.arange(1,NM+1);pr=1/n**1.;pr=.8*pr/pr.sum();p0=.2;ln=np.log(n);H=[]
    for k in range(it):
        post=np.zeros(NM+1);like(Z,P,O,pr,p0,post);q=post[:-1]+0.;p0=max(post[-1],1)/(post.sum()+1);
        # half free, half smooth (moving window of 20 % around n)
        cs=np.r_[0,np.cumsum(q)];lo=np.searchsorted(n,n/1.25,'left');hi=np.searchsorted(n,n*1.25,'right');sm=(cs[hi]-cs[lo])/(hi-lo);a=(q*np.minimum(1,q/(q+3))+sm*3/(q+3)*1.+1e-6);pr=a/a.sum()*(1-p0)
    return pr,p0
def groups(T):
    """columns with fraction structure and groups that share n"""
    f=Path(f'scratch/links/hidn/{T}.pkl')
    if not f.exists():return {},[]
    O=pickle.load(open(f,'rb'));C={c:(d['P'],d['m']) for c,d in O['cols'].items()};G=[]
    for a,b,z,oa,ob,g,h,s in O['pairs']:
        if z>7 and h>s+.03:G.append(((a,oa),(b,ob)))
    return C,G
class Hid:
    def __init__(s,T,R):
        s.T=T;s.C,s.G=groups(T);s.M={}
        for c in s.C:s.M[(c,)]=((c,0),)
        for g in s.G:s.M[tuple(x[0] for x in g)]=g
        s.fit={}
        for k,g in s.M.items():Z,P,O=s.res(R,g);s.fit[k]=fit(Z,P,O)
    def res(s,X,g):return np.column_stack([(codes(s.T,c,X[c])-s.C[c][1])%s.C[c][0] for c,o in g]).astype(np.int64),np.array([s.C[c][0] for c,o in g],np.int64),np.array([o for c,o in g],np.int64)
    def F(s,X,names=False):
        o=[];nm=[];S={}
        for k,g in s.M.items():
            Z,P,O=s.res(X,g);pr,p0=s.fit[k];L,E,B=like(Z,P,O,pr,p0,np.zeros(NM+1));l=np.log(L);S[k]=l;o+=[l,E,B];nm+=['+'.join(k)+x for x in(' llr',' logn',' n')]
            if len(k)>1:o.append(l-sum(S[(c,)] for c in k));nm.append('+'.join(k)+' coupling')
        return (np.column_stack(o),nm) if names else np.column_stack(o)
if __name__=='__main__':
    from joblib import Parallel,delayed
    TS=(TABLES if sys.argv[2]=='all' else sys.argv[2].split(','))
    if sys.argv[1]=='show':
        for T in TS:
            t,y,r,q=ref(T);H=Hid(T,t.x[r]);print(T,H.C,H.G)
            for k,(pr,p0) in H.fit.items():a=np.argsort(-pr)[:14]+1;print('  ',k,f'without structure {p0:.2f}','median n',int(np.searchsorted(np.cumsum(pr)/pr.sum(),.5))+1,'most frequent',a.tolist())
        sys.exit()
    from scratch.donorlink import rawrows
    au=lambda a,b:(lambda r:(r[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(pd.Series(np.r_[a,b]).rank().to_numpy())
    if sys.argv[1]=='check':
        N=int(sys.argv[3])
        for T in TS:
            t,y,r,q=ref(T);H=Hid(T,t.x[r]);X=pd.concat(rawrows.rows(T,N),ignore_index=True);g=np.concatenate([np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{k}.npz',allow_pickle=True)['g'].astype(int) for k in range(4)]);F,nm=H.F(X,True);U=H.F(t.x[q&(y==0)])
            for j,n in enumerate(nm):
                if n.endswith('logn') or n.endswith(' n'):continue
                print(f'{T} {n:26s} hold-out reals above G1..G9',' '.join(f'{au(U[:,j],F[g==k,j]):.3f}' if (g==k).any() else '.' for k in range(1,10)),'| cached reals',f'{au(U[:,j],F[g==0,j]):.3f}',flush=True)
        sys.exit()
    D=Path(sys.argv[1]);D.mkdir(exist_ok=True,parents=True);t0=time.time();NS=sys.argv[3].split(',')
    def one(T,N):
        f=D/f'z{N}_{T}.npy'
        if f.exists():return
        t,y,r,q=ref(T);H=Hid(T,t.x[r])
        if not H.M:return f'{T} no columns'
        F=np.concatenate([H.F(x) for x in rawrows.rows(T,int(N))]);np.save(f.with_suffix('.tmp.npy'),F.astype('f2'));f.with_suffix('.tmp.npy').replace(f);return f'{T} {N} {F.shape} {time.time()-t0:.0f}s'
    for o in Parallel(n_jobs=int(sys.argv[4]) if len(sys.argv)>4 else 4)(delayed(one)(T,N) for T in TS for N in NS):
        if o:print(o,flush=True)
