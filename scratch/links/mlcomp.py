"""Composition of the test from the row likelihoods of the final models: for every allowed set of present generators (3 to 7, each 30..cap rows, number of real rows known or synthetic share .15 to .30) the largest mixture likelihood sum_i log sum_g theta_g r_g(x_i) (EM with bounds), then weights over the sets with the prior of post17.py (number present, share at the floor). Independent of the simulated moments of zc7.py: a second opinion on which generators are present.
usage: mlcomp.py FINAL COMPOSITION(for comparison) [T,T] ; env LTEMP (.6, power of the likelihood, rows of a copy are not independent evidence), TPX (factor on the log likelihood ratios), TILT=1 with the copy tilt, EVD=1.2,.5 with the shared-record evidence (weights for G1 G2 G4 and for G6), SAVE=NAME writes post10_<NAME>.npz"""
import sys,os,math,numpy as np,numba as nb
from itertools import combinations
from src.data import TABLES
from scratch.donorlink.cbase import index,y
from scratch.links.post16 import EX,CAP,CAPN,CN
TE,TX=float(os.environ.get('LTEMP','.6')),float(os.environ.get('TPX','1'));PK=np.zeros(10);PK[3:8]=[.003,.055,.031,.125,.786];RHO,SL=.545,.4
@nb.njit(cache=True,fastmath=True)
def mstep(m,on,lo,cap,s0,s1,th):
    """bounded maximisation of sum m_g log th_g; index 0 = reals; synthetic share between s0 and s1"""
    n=m.sum()
    def_=0
    for mode in range(2):
        # mode 0: share free, common multiplier with the reals ; mode 1: share fixed at the violated bound
        a,b=1e-9,1e9
        if mode==0:
            for _ in range(60):
                mu=np.sqrt(a*b);t=m[0]/mu
                for g in range(1,10):
                    if on[g]:t+=min(max(m[g]/mu,lo),cap)
                if t>1:a=mu
                else:b=mu
            s=0.
            for g in range(1,10):
                th[g]=min(max(m[g]/mu,lo),cap) if on[g] else 0.;s+=th[g]
            if s>=s0-1e-12 and s<=s1+1e-12:
                th[0]=1-s;return
            tg=s0 if s<s0 else s1
        else:
            for _ in range(60):
                mu=np.sqrt(a*b);t=0.
                for g in range(1,10):
                    if on[g]:t+=min(max(m[g]/mu,lo),cap)
                if t>tg:a=mu
                else:b=mu
            s=0.
            for g in range(1,10):
                th[g]=min(max(m[g]/mu,lo),cap) if on[g] else 0.;s+=th[g]
            th[0]=1-s;return
@nb.njit(cache=True,fastmath=True)
def fit(r,on,lo,cap,s0,s1,th0,it):
    n=len(r);th=th0.copy();m=np.zeros(10);w=np.zeros(10);mstep(th*n,on,lo,cap,s0,s1,th);l=0.;lp=-1e300
    for k in range(it):
        m[:]=0;l=0.
        for i in range(n):
            t=0.
            for g in range(10):
                w[g]=th[g]*r[i,g];t+=w[g]
            l+=np.log(t)
            for g in range(10):m[g]+=w[g]/t
        if k>20 and l-lp<1e-3:break
        lp=l;mstep(m,on,lo,cap,s0,s1,th)
    return l,th
def table(T,L):
    n=len(L);r=np.exp(np.clip(TX*(L-L[:,[0]]),-30,30));cap=min(CAPN,max(np.ceil(CAP*n),30))/n;lo=30/n;ex=EX.get(T);s0,s1=((n-ex)/n,)*2 if ex else (.15,.30);on=np.ones(10,bool);l0,free=fit(r,on,0.,1.,0.,1.,np.full(10,.1),3000);w=free*r;w/=w.sum(1,keepdims=True);sure=[g for g in range(1,10) if (w[:,g]>.95).sum()>=8];q=np.arange(31,int(cap*n)+1.);R=[]
    for k in range(3,8):
        for p in combinations([g for g in range(1,10) if g not in sure],k-len(sure)) if k>=len(sure) else ():
            p=sorted(sure+list(p));on=np.zeros(10,bool);on[0]=True;on[p]=True
            if k*lo>s1+1e-9 or k*cap<s0-1e-9:continue
            l,th=fit(r,on,lo,cap,s0,s1,np.maximum(free,lo)*on,400);c=th[p]*n;pr=sum(math.log(RHO) if v<=31 or len(q)==0 else math.log((1-RHO)*v**-SL/(q**-SL).sum()*2.5*max(6.,.12*v)) for v in c);R.append((TE*l+math.log(PK[k]/CN[k]+1e-300)+pr,p,th*n,l))
    v=np.array([a[0] for a in R]);v=np.exp(v-v.max());v/=v.sum();C=v@np.array([a[2] for a in R]);Q=np.array([v[[g in a[1] for a in R]].sum() for g in range(1,10)]);return C,Q,free*n,max(a[3] for a in R)-l0,len(R)
if __name__=='__main__':
    F,CO=sys.argv[1:3];TB=sys.argv[3].split(',') if len(sys.argv)>3 and sys.argv[3]!='all' else TABLES;Z=np.load(f'scratch/donorlink/final_{F}.npz');L=Z['L'].astype(float).copy();K=np.load(f'scratch/donorlink/post10_{CO}.npz');TL=list(TABLES);CC=np.zeros((38,10));QQ=np.zeros((38,9))
    if not os.environ.get('TILT'):L[:,1:]-=Z['F']
    if os.environ.get('EVD'):
        ea,e6=map(float,os.environ['EVD'].split(','));L[:,[1,2,4]]+=ea*np.clip(Z['E'][:,0],-5,5)[:,None];L[:,6]+=e6*np.clip(Z['E'][:,1],-5,5)
    from joblib import Parallel,delayed
    IX={T:index[TL.index(T)][y[index[TL.index(T)]]<0] for T in TB};RS=Parallel(n_jobs=int(os.environ.get('PJ','5')))(delayed(table)(T,L[IX[T]]) for T in TB)
    for T,(C,Q,f,d,m) in zip(TB,RS):
        i=TL.index(T);ix=IX[T];CC[i],QQ[i]=C,Q;n=len(ix)
        print(T,n,f'known {n-EX[T]:.0f}' if T in EX else '',f'free {f[1:].sum():.0f} design costs {d:.1f} nats, {m} sets |',' '.join(f'G{g} {C[g]:.0f}({Q[g-1]:.2f}) [{f[g]:.0f}] {K["C"][i,g]:.0f}({K["Q"][i,g-1]:.2f})'+('*' if abs(Q[g-1]-K["Q"][i,g-1])>.3 else '') for g in range(1,10) if Q[g-1]>.03 or K['Q'][i,g-1]>.03),flush=True)
    if os.environ.get('SAVE'):np.savez(f"scratch/donorlink/post10_{os.environ['SAVE']}.npz",C=CC,Q=QQ)
