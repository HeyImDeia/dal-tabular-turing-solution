"""Composition of the test per table from the moments of zc6.py: posterior of the ACTUAL numbers of rows per generator in this one test set.
Differences to post15.py: (1) the error of the moment equation is the spread of the scores inside every generator plus the spread between trained copies, not the spread of all test rows (that one also holds the randomness of the counts themselves); (2) the counts are sampled (Gibbs, parallel tempering) under the design facts instead of the best fit per set of generators: 0 or 30..cap rows per generator, 3 to 7 generators, number of real rows known exactly where exact.py found it, otherwise a synthetic share of .15 to .30; prior of the counts (floor of 30 rows, slope above) and of the number of generators learned over all tables.
usage: post16.py PARTS NEWNAME PREFIX -> scratch/donorlink/post10_<NEWNAME>.npz (C expected rows, Q presence, PO row posterior from PARTS like post15.py; PARTS '-' = no PO) ; post16.py test PREFIX T,T = check on simulated test sets
env EXACT (default scratch/links/exact.npz), INF 1.2 (factor on the errors), SW 4000 sweeps, OLD=1 errors as in post15.py"""
import sys,os,math,numpy as np,numba as nb
from pathlib import Path
from scipy.special import logsumexp
from src.data import TABLES
E=lambda k,v:type(v)(os.environ.get(k,v));INF,SW,OLD,CAP,CAPN,TP=E('INF',1.2),E('SW',4000),E('OLD',0),E('CAP',.095),E('CAPN',352),E('TP',1.15)
EX={k:float(v) for k,v in np.load(E('EXACT','scratch/links/exact.npz')).items()};MODEL=(3,6,7,8,9)
KAP=E('KAP',0.)
def realmean(Fr,ho,kap):
    """mean score vector of the reals: the reals of the caches look slightly more real than unseen ones (hold-out reals), so they are tilted by exp(-kap x log odds of being real); kap is fitted over all tables (tilt)"""
    l=np.clip(np.log(Fr[:,0]+1e-6)-np.log(1-Fr[:,0]+1e-6),-6,6);w=np.where(ho,1.,np.exp(-kap*(l-l[~ho].mean())) if (~ho).any() else 1.);w[~ho]*=(~ho).sum()/max(w[~ho].sum(),1e-9);return (w[:,None]*Fr).sum(0)/w.sum(),w
def kappa(PF,TB):
    a=b=0;o=[]
    for T in TB:
        z=np.load(f'scratch/donorlink/vs/{PF}_{T}.npz');Fr,ho=z['Fr'].astype(float),z['ho'];p=Fr[:,0];l=np.clip(np.log(p+1e-6)-np.log(1-p+1e-6),-6,6);d=p[ho].mean()-p[~ho].mean();s=-np.cov(l[~ho],p[~ho])[0,1];v=p.var()*(1/ho.sum()+1/(~ho).sum())+1e-9;a+=s*d/v;b+=s*s/v;o.append(d)
    return a/b,1/np.sqrt(b),np.mean(o)
def tilt(PF,TB,say=True):
    """kap from two sources: hold-out reals against cached reals (kappa) and the known totals of the tables in EXACT (sum of the nine estimates must be n - number of reals; squared z cut at 9)"""
    global KAP
    k0,s0,dm=kappa(PF,TB);A={T:dict(np.load(f'scratch/donorlink/vs/{PF}_{T}.npz')) for T in TB if T in EX};u=np.ones(9);R=[];keep=KAP
    for k in np.arange(0,.0801,.005):
        KAP=float(k);z=[]
        for T,a in A.items():x,V=moments(a);n=(a['y']<0).sum();z.append((x.sum()*n-(n-EX[T]))/(n*np.sqrt(u@V@u)))
        z=np.array(z);R.append((np.minimum(z**2,9).sum()+((k-k0)/s0)**2,k,np.sqrt((z**2).mean()),z.mean()))
    KAP=keep;b=min(R)
    if say:print(f'tilt from the hold-out reals {k0:.3f} +- {s0:.3f} (mean p0 {dm:+.4f}); with {len(A)} known totals {b[1]:.3f} (rms z {b[2]:.2f} mean {b[3]:+.2f}; without tilt {R[0][2]:.2f} {R[0][3]:+.2f})')
    return b[1]
def cov(P):return np.cov(P.T) if len(P)>1 else np.zeros((P.shape[1],)*2)
def moments(a,Fe=None,Fr=None,x0=None):
    """moment equation of one table: estimate x (shares) and its covariance"""
    y=a['y'];Fe=a['Ft'][y<0].astype(float) if Fe is None else Fe;Fr=a['Fr'].astype(float) if Fr is None else Fr;n=len(Fe);m0=realmean(Fr,a['ho'],KAP)[0] if len(Fr)==len(a['ho']) else Fr.mean(0);A=(a['Sm']-m0).T[1:];d=(Fe.mean(0)-m0)[1:];PR,PG,PC=a['PR'].astype(float),a['PG'],a['PC'];cg=[];bg=[]
    for g in range(1,10):
        q=PG==g;P,c=PR[q],PC[q];w=np.mean([cov(P[c==k]) for k in np.unique(c)],0);cg.append(w[1:,1:]);M=np.array([P[c==k].mean(0) for k in np.unique(c)]);nk=np.mean([(c==k).sum() for k in np.unique(c)]);b=cov(M)-w/nk if g in MODEL else np.zeros_like(w);v,U=np.linalg.eigh((b+b.T)/2);bg.append(((U*np.clip(v,0,None))@U.T)[1:,1:])
    C0=cov(Fr)[1:,1:];x=np.maximum(a['xn'],0) if x0 is None else x0
    for _ in range(4):
        p0=1-x.sum();S=(cov(Fe)[1:,1:]/n if OLD else (sum(x[g]*cg[g] for g in range(9))+p0*C0)/n)+p0**2*C0/len(Fr)
        if not OLD:S=S+sum(x[g]**2*bg[g] for g in range(9))
        W=np.linalg.inv(S+1e-9*np.eye(9));V=np.linalg.inv(A.T@W@A);xh=V@A.T@W@d;x=np.clip(xh,0,CAP);x=x*min(1,.35/max(x.sum(),1e-9))
    return xh,V
BETA=np.r_[1.,.6,.36,.2,.11,.06,.03,.014,.005,0.]
@nb.njit(cache=True)
def sweep(h,J,lc,lk,cap,lo,hi,b,c,w,v):
    """one sweep of one replica: 9 draws of one count, 9 of the split of the rows of two generators; the likelihood has the power b"""
    G=9
    for u in range(18):
        g=np.random.randint(G);tot=0;k=0
        for i in range(G):tot+=c[i];k+=c[i]>0
        if u%2==0:   # one generator alone
            k0=k-(c[g]>0);r=tot-c[g];q1=h[g]
            for i in range(G):
                if i!=g:q1-=J[g,i]*c[i]
            m=0
            for x in range(0,cap+1):
                if x>0 and x<30:continue
                if not lo<=r+x<=hi:continue
                w[m]=b*(q1*x-.5*J[g,g]*x*x)+(lc[x] if x>0 else 0.)+lk[k0+(x>0)];v[m]=x;m+=1
            if m==0:continue
            mx=w[:m].max();q=np.exp(w[:m]-mx);z=np.random.random()*q.sum();a=0.;j=0
            while j<m-1:
                a+=q[j]
                if a>=z:break
                j+=1
            c[g]=v[j]
        else:   # move rows between two generators
            e=np.random.randint(G)
            if e==g:continue
            t=c[g]+c[e];k0=k-(c[g]>0)-(c[e]>0);b1=h[g];b2=h[e]
            for i in range(G):
                if i!=g and i!=e:b1-=J[g,i]*c[i];b2-=J[e,i]*c[i]
            m=0
            for x in range(0,min(cap,t)+1):
                o=t-x
                if (0<x<30) or (0<o<30) or o>cap:continue
                w[m]=b*(b1*x+b2*o-.5*J[g,g]*x*x-.5*J[e,e]*o*o-J[g,e]*x*o)+(lc[x] if x>0 else 0.)+(lc[o] if o>0 else 0.)+lk[k0+(x>0)+(o>0)];v[m]=x;m+=1
            if m==0:continue
            mx=w[:m].max();q=np.exp(w[:m]-mx);z=np.random.random()*q.sum();a=0.;j=0
            while j<m-1:
                a+=q[j]
                if a>=z:break
                j+=1
            c[g]=v[j];c[e]=t-v[j]
@nb.njit(cache=True)
def gibbs(h,J,lc,lk,cap,lo,hi,sw,seed,c,beta):
    """h, J: linear and quadratic part of the log likelihood of the counts; lc[c] log prior of a count (present), lk[k] log prior of one set of k present generators; lo..hi allowed total. Parallel tempering: replicas with the likelihood to the powers beta exchange their states, because a known total and the floor of 30 rows separate the solutions (another set of generators needs several counts to move at once). Returns the counts of the replica with power 1"""
    np.random.seed(seed);G=9;K=len(beta);out=np.zeros((sw,G),np.int16);w=np.zeros(cap+1);v=np.zeros(cap+1,np.int64);S=np.zeros((K,G),np.int64);L=np.zeros(K)
    for r in range(K):S[r]=c
    for s in range(sw+sw//2):
        for r in range(K):
            sweep(h,J,lc,lk,cap,lo,hi,beta[r],S[r],w,v);e=0.
            for i in range(G):
                e+=h[i]*S[r,i]
                for q in range(G):e-=.5*J[i,q]*S[r,i]*S[r,q]
            L[r]=e
        for r in range(s%2,K-1,2):
            if np.log(np.random.random()+1e-300)<(beta[r]-beta[r+1])*(L[r+1]-L[r]):
                for i in range(G):x=S[r,i];S[r,i]=S[r+1,i];S[r+1,i]=x
                x_=L[r];L[r]=L[r+1];L[r+1]=x_
        if s>=sw//2:out[s-sw//2]=S[0]
    return out
CN=np.array([math.comb(9,j) for j in range(10)],float)
capn=lambda n:int(min(CAPN,max(np.ceil(CAP*n),30)))
def sample(x,V,n,ex,par,lk,sw,seed):
    J=np.linalg.inv(V*n*n*INF**2);h=J@(x*n);cap=capn(n);lc=prior(par,cap);lo,hi=(round(n-ex)-1,round(n-ex)+1) if ex else (int(np.ceil(.15*n)),int(np.floor(.30*n)));R=[]
    for ch in range(3):   # three chains from different starts
        rg=np.random.default_rng(seed*10+ch);k=rg.permutation(9)[:7] if ch else np.argsort(-x)[:7];c=np.zeros(9,np.int64);t=(lo+hi)//2;c[k]=30;o=list(k)
        while c.sum()<t:
            i=o[rg.integers(len(o))];c[i]+=min(cap-c[i],t-c.sum(),5)
            if all(c[i]>=cap for i in o):break
        while c.sum()>hi:c[o.pop()]=0
        R.append(gibbs(h,J,lc,lk,cap,lo,hi,sw,seed*10+ch,c,BETA))
    return R
def prior(par,cap):
    """log prior of the count of a present generator in a table whose counts may reach cap: share rho at the floor (30 rows), above it exp(-slope x log)"""
    rho,sl=par;c=np.arange(CAPN+1);lc=np.full(CAPN+1,-1e9)
    if cap<=30:lc[30]=0.;return lc
    q=np.where((c>30)&(c<=cap),np.maximum(c,1.)**-sl,0.);lc[31:cap+1]=np.log((1-rho)*q[31:cap+1]/q.sum());lc[30]=np.log(rho);return lc
def slope(S,D):
    """best slope: every table with its own largest count"""
    U=[(s[s>30].astype(float),capn(D[T][2])) for T,s in S.items()];U=[(np.log(u).sum(),len(u),c) for u,c in U if len(u)];return min((sum(sl*a+m*np.log((np.arange(31,c+1.)**-sl).sum()) for a,m,c in U),sl) for sl in np.arange(0,3.01,.1))[1]
def fitprior(par,lk,D,sw,it=6,say=False):
    for z in range(it):
        S={T:np.concatenate(sample(*D[T],par,lk,sw,i+1)) for i,T in enumerate(D)};c=np.concatenate([s.ravel() for T,s in S.items() if capn(D[T][2])>30]);p=c[c>0];rho=(p==30).mean()*.98+.01;best=slope(S,D);k=np.concatenate([(s>0).sum(1) for s in S.values()]);h=np.array([(k==j).mean() for j in range(10)])*len(D)+.1*((np.arange(10)>=3)&(np.arange(10)<=7));h/=h.sum();lk=np.log(h/CN+1e-300);par=(rho,best)
        if say:print(f'round {z}: at the floor {rho:.3f} slope {best:.1f} number present',h[3:8].round(3),flush=True)
    return par,lk,S
LK0=np.where((np.arange(10)>=3)&(np.arange(10)<=7),np.log(1/5/CN),-1e300)
def profile(x,V,n,ex,pk,INFO=1.5):
    """the method of post15.py for the comparison: best fit for every set of generators, weights exp(-chi2/2)"""
    from itertools import combinations
    V=V*INFO**2;u=np.ones(9)
    if ex:g=V@u/(u@V@u+(.7/n)**2);x=x+g*(1-ex/n-x.sum());V=V-np.outer(g,u@V);V=(V+V.T)/2+1e-10*np.eye(9)
    W=np.linalg.inv(V+1e-12*np.eye(9));q=W@x;PAT=[p for k in range(3,8) for p in combinations(range(9),k)];R=[];Z=[]
    for p in PAT:
        lo,hi=np.full(9,0.),np.full(9,1e-6);pp=list(p);cp=min(CAP,CAPN/n);lo[pp]=min(30/n,cp);hi[pp]=max(cp,30/n*1.2);z=np.clip(x,lo,hi)
        for _ in range(100):
            z0=z.copy()
            for j in range(9):z[j]=np.clip((q[j]-W[j]@z+W[j,j]*z[j])/W[j,j],lo[j],hi[j])
            if abs(z-z0).max()<1e-6:break
        R.append(float((x-z)@W@(x-z)));Z.append(z)
    KS=np.array([len(p) for p in PAT]);cn=np.bincount(KS,minlength=10);v=-.5*np.array(R)+np.log(pk[KS]/cn[KS]+1e-300);v=np.exp(v-v.max());v/=v.sum();M=np.zeros((len(PAT),9));
    for j,p in enumerate(PAT):M[j,list(p)]=1
    return v@np.array(Z)*n,v@M
def fakeset(a,rg,n,nr):
    """simulated test set: nr real rows and n - nr rows of 5 to 7 generators, every trained generator from one copy"""
    PR,PG,PC=a['PR'].astype(float),a['PG'],a['PC'];Fr=a['Fr'].astype(float);cap=int(min(CAPN,CAP*n));m=n-nr
    while True:
        k=rg.choice([4,5,6,7],p=[.05,.05,.1,.8]);g=rg.permutation(9)[:k]+1;c=np.where(rg.random(k)<.4,30,np.exp(rg.uniform(np.log(30),np.log(cap+1),k)).astype(int));o=rg.integers(k);c[o]+=m-c.sum()
        if 30<=c[o]<=cap:break
    rows=[Fr[rg.integers(len(Fr),size=nr)]];cnt=np.zeros(9,int)
    for h,z in zip(g,c):
        cp=rg.choice(np.unique(PC[PG==h])) if h in MODEL else None;q=np.flatnonzero((PG==h)&((PC==cp) if cp is not None else True));rows.append(PR[rg.choice(q,z,replace=False)]);cnt[h-1]=z
    return np.concatenate(rows),Fr[rg.integers(len(Fr),size=len(Fr))],cnt
if __name__=='__main__':
    if sys.argv[1]=='test':
        PF=sys.argv[2];NS=int(sys.argv[4]) if len(sys.argv)>4 else 12;tot={};pk=np.zeros(10);pk[7]=.8;pk[[3,4,5,6]]=.05;par=(.4,1.);lk=np.log(np.maximum(pk/CN,1e-300))
        for T in sys.argv[3].split(','):
            a=dict(np.load(f'scratch/donorlink/vs/{PF}_{T}.npz'));n=int((a['y']<0).sum());nr=int(EX.get(T) or round(.77*n));res={}
            for s in range(NS):
                rg=np.random.default_rng([s,int(T[1:])]);Fe,Fr,c=fakeset(a,rg,n,nr);ex=nr if T in EX else None
                x,V=moments(a,Fe,Fr,np.full(9,.025));S=np.concatenate(sample(x,V,n,ex,par,lk,E("TSW",600),s));res.setdefault('new',[]).append((S.mean(0),(S>0).mean(0),c))
                globals()['OLD']=1;x,V=moments(a,Fe,Fr,np.full(9,.025));globals()['OLD']=0;q=profile(x,V,n,ex,pk);res.setdefault('old',[]).append((*q,c))
            for m,r in res.items():
                e=np.array([v[0]-v[2] for v in r]);Q=np.clip(np.array([v[1] for v in r]),.01,.99);P=np.array([v[2] for v in r])>0;l=-(P*np.log(Q)+(1-P)*np.log(1-Q));tot.setdefault(m,[]).append((np.sqrt((e**2).mean()),l.mean(),(Q>.5)[P].mean(),(Q>.5)[~P].mean()));print(T,m,'error of the counts %.1f presence loss %.3f found %.2f false %.2f'%tot[m][-1],flush=True)
        for m,v in tot.items():print('mean',m,'error of the counts %.2f presence loss %.4f found %.3f false %.3f'%tuple(np.mean(v,0)))
        sys.exit()
    if True:
        PARTS,NEW,PF=sys.argv[1:4];f=f'scratch/donorlink/post10_{NEW}.npz';assert not os.path.exists(f),f;D={}
        KAP=tilt(PF,TABLES)
        for T in TABLES:
            a=np.load(f'scratch/donorlink/vs/{PF}_{T}.npz');x,V=moments(a);D[T]=(x,V,int((a['y']<0).sum()),EX.get(T))
        par,lk,_=fitprior((.4,1.),LK0,D,400,6,True);C=np.zeros((38,10));Q=np.zeros((38,9))
        for i,T in enumerate(TABLES):
            R=sample(*D[T],par,lk,SW,99+i);S=np.concatenate(R);n=D[T][2];C[i,1:]=S.mean(0);C[i,0]=n-C[i,1:].sum();Q[i]=(S>0).mean(0);ch=np.array([(r>0).mean(0) for r in R]);x,V=D[T][:2];print(T,n,'|',' '.join(f'G{g+1} {C[i,g+1]:.0f}({Q[i,g]:.2f}) [{x[g]*n:.0f}+-{np.sqrt(V[g,g])*n:.0f}]' for g in range(9)),f'= {C[i,1:].sum():.0f} chains differ {np.ptp(ch,0).max():.2f}',flush=True)
        O=dict(C=C,Q=Q)
        if PARTS!='-':
            from scratch.donorlink.cbase import y,index
            PO=np.zeros((len(y),10))
            for i,T in enumerate(TABLES):
                ix=index[i];te=y[ix]<0;L=np.mean([np.log(np.load(Path('scratch/g6hunt/pred')/t/f'{T}.npz')['P'].astype(float)+1e-7).mean(0) for t in PARTS.split(',')],0);L=TP*(L-L[:,[0]]);t_=np.maximum(C[i],1e-3)/te.sum();c=np.log(t_)
                for _ in range(500):
                    S=L[te]+c;S-=logsumexp(S,1,keepdims=True);m=np.exp(S).mean(0);c+=.7*np.log(t_/np.maximum(m,1e-12))
                    if abs(m-t_).max()<1e-7:break
                S=L+c;PO[ix]=np.exp(S-logsumexp(S,1,keepdims=True))
            O['PO']=PO
        np.savez(f,**O);print('expected present cells',Q.sum().round(1),'uncertain (.1-.9)',int(((Q>.1)&(Q<.9)).sum()))
