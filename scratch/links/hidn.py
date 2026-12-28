"""Hidden group sizes: columns that are (whole number) / n on the exact decimal grid. Step 1: per column the period P (steps of one raw unit) and zero m for which the smallest denominators are far below chance. Step 2: pairs of columns that share n (also n-1, n+1, n-2 ...), against pairs shuffled between the rows.
usage: hidn.py T,T|all -> scratch/links/hidn/<T>.pkl"""
import sys,pickle,time,numpy as np,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from numba import njit
from joblib import Parallel,delayed
from src.data import TABLES,read_table
from scratch.links.unit3 import codes
Q=300
@njit(nogil=True)
def small(k,P,m,Q):
    """smallest n <= Q for which (k - m) n / P is whole within half a step; Q+1 if none"""
    o=np.zeros(len(k),np.int64)
    for i in range(len(k)):
        z=(k[i]-m)%P;o[i]=Q+1
        for n in range(1,Q+1):
            r=(z*n)%P
            if 2*min(r,P-r)<=n:o[i]=n;break
    return o
@njit(nogil=True)
def mat(k,P,m,N0,N1):
    o=np.zeros((len(k),N1-N0+1),np.bool_)
    for i in range(len(k)):
        z=(k[i]-m)%P
        for n in range(N0,N1+1):
            r=(z*abs(n))%P
            o[i,n-N0]=(2*min(r,P-r)<=abs(n)) and n>0
    return o
def base(P):
    """chance distribution of the smallest denominator (random residues)"""
    r=np.random.default_rng(1).integers(0,P,20000);return np.cumsum(np.bincount(small(r,P,0,Q),minlength=Q+2)[:Q+2])/20000
_b={}
def sc(q,P):
    if P not in _b:_b[P]=base(P)
    c=np.maximum(_b[P],2e-5);return -np.log(c[q])
def column(k,seed=0):
    rg=np.random.default_rng(seed);R=int(np.ptp(k));u,n=np.unique(k,return_counts=True);w=np.repeat(u,np.minimum(n,2));w=w if len(w)<=1200 else rg.choice(w,1200,replace=False);B=[]
    for base_ in(1,2,24,12,6,7,3):
        for j in range(2,8):
            P=base_*10**j
            if P<200 or P>3.2*R or (base_ not in(1,2) and P<2000):continue
            r=k%P;a,c=np.unique(r,return_counts=True);C=set(int(z) for z in a[np.argsort(-c)[:5]]);C|={int((z+round(P*f))%P) for z in list(C)[:3] for f in(.5,1/3,2/3,.25,.75)}
            for m in C:q=small(w[:400],P,m,Q);B.append((sc(q,P).mean(),P,m))
    if not B:return None
    B.sort(reverse=True);o=[]
    for s,P,m in B[:12]:q=small(w,P,m,Q);o.append((sc(q,P).mean(),P,m,float((q<=20).mean()),float((q<=100).mean())))
    o.sort(reverse=True);return o[0]+(len(w),)
OFF=[(0,0),(0,-1),(-1,0),(-1,-1),(0,1),(1,0),(0,-2),(-2,0),(-1,-2),(-2,-1)]
def work(T,NM=500):
    t=read_table(T);y=np.asarray(t.y);X=t.x[y==0];O={'cols':{},'pairs':[]};K={}
    for c in t.num:
        k=codes(T,c,X[c])
        if k is None or np.ptp(k)<200 or len(np.unique(k))<40:continue
        b=column(k);K[c]=k
        # expected score by chance is 1 (exponential), its error 1/sqrt(n)
        if b and b[0]>1+4.5/np.sqrt(b[5]):O['cols'][c]=dict(score=b[0],P=b[1],m=b[2],q20=b[3],q100=b[4])
    # step 1b: columns that show nothing alone but share n with another column: periods 1000, 10000, 100000 .. with the three most frequent residues as zero
    rg=np.random.default_rng(4);n=len(X);i=rg.permutation(n)[:1500];S=[rg.permutation(len(i)) for _ in range(3)];GT=(20,50,100,200,400);B={c:(d['P'],d['m']) for c,d in O['cols'].items()}
    for c in K:
        if c not in B:b=column(K[c]);B[c]=(b[1],b[2]) if b else None
    M1={c:mat(K[c][i],*B[c],-2,NM+3) for c in B if B[c]};alone=set(O['cols']);f=Path(f'scratch/links/lines/{T}.pkl');PR={frozenset((d['a'],d['b'])) for d in (pickle.load(open(f,'rb')) if f.exists() else []) if max(l[2] for l in d['lines'])>=.2};same=lambda a,b:not(a in alone or b in alone) and frozenset((a,b)) in PR   # columns that are proportional in many rows (lines.py) and show no fractions of their own are handled as pairs
    for c in K:
        if c in O['cols']:continue
        k=K[c];best=None
        for P in(200,1000,10000,100000):
            if P>3.2*np.ptp(k) or np.ptp(k)>60*P and P<1000:continue
            r,q=np.unique(k%P,return_counts=True)
            for m in r[np.argsort(-q)[:3]]:
                A=mat(k[i],P,int(m),-2,NM+3)
                for c2,Y in M1.items():
                    if c2==c or same(c,c2):continue
                    for oa,ob in((0,0),(0,-1),(-1,0)):
                        a=A[:,3+oa:3+oa+NM];b=Y[:,3+ob:3+ob+NM];f=lambda Y_:(lambda V:np.array([V[:,:g].any(1).mean() for g in GT]))(a&Y_);h=f(b);s_=np.mean([f(b[p]) for p in S],0);z=float(((h-s_)/np.sqrt(np.maximum(s_*(1-s_),1/len(i))/len(i))).max())
                        if best is None or z>best[0]:best=(z,P,int(m),c2)
        if best and best[0]>12:
            _,P,m,c2=best
            for c_,(P_,m_) in((c,(P,m)),(c2,B[c2])):
                if c_ not in O['cols']:q=small(K[c_],P_,m_,Q);O['cols'][c_]=dict(score=float(sc(q,P_).mean()),P=P_,m=m_,q20=float((q<=20).mean()),q100=float((q<=100).mean()))
    rg=np.random.default_rng(3);C=list(O['cols']);n=len(X);i=rg.permutation(n)[:1500];S=[rg.permutation(len(i)) for _ in range(4)];M={c:mat(K[c][i],O['cols'][c]['P'],O['cols'][c]['m'],-2,NM+3) for c in C}
    G=np.array([10,20,50,100,200,400])
    for a in range(len(C)):
        for b in range(a+1,len(C)):
            if same(C[a],C[b]):continue
            Z=None
            for oa,ob in OFF:
                A=M[C[a]][:,3+oa:3+oa+NM];B=M[C[b]][:,3+ob:3+ob+NM];f=lambda Y:(lambda V:np.array([V[:,:g].any(1).mean() for g in G]))(A&Y);h=f(B);s=np.mean([f(B[p]) for p in S],0);z=(h-s)/np.sqrt(np.maximum(s*(1-s),1/len(i))/len(i));k=int(z.argmax())
                if Z is None or z[k]>Z[0]:Z=(float(z[k]),oa,ob,int(G[k]),float(h[k]),float(s[k]))
            if Z[0]>6:O['pairs'].append((C[a],C[b])+Z)
    O['pairs'].sort(key=lambda z:-z[2]);D=Path('scratch/links/hidn');D.mkdir(exist_ok=True);pickle.dump(O,open(D/f'{T}.pkl','wb'));return T,O
if __name__=='__main__':
    for T,O in Parallel(n_jobs=3)(delayed(work)(T) for T in (TABLES if sys.argv[1]=='all' else sys.argv[1].split(','))):
        print(f"{T} columns: "+' '.join(f"{c}(P{d['P']} m{d['m']} score {d['score']:.2f} q<=20 {d['q20']:.2f} q<=100 {d['q100']:.2f})" for c,d in sorted(O['cols'].items(),key=lambda z:-z[1]['score'])))
        for p in O['pairs'][:10]:print(f"   {T} {p[0]}/{p[1]} n{p[3]:+d}, n{p[4]:+d}: n<={p[5]} {p[6]:.3f} against {p[7]:.3f} (z {p[2]:.0f})")
        sys.stdout.flush()
