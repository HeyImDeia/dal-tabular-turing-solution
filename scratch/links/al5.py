"""Exact alignment of two tables that hold rows of one source. Every table rounds the source numbers to its own number of decimals and rescales them, so a shared record obeys u = a*v + b up to half a rounding step of both tables.
1. candidate twins from the rough maps of sial4.pkl (3 % tolerance, equal categories), 2. exact line per number column by RANSAC on the candidates, tolerance = rounding steps, 3. twins again with exact tolerances, 4. every other column pair is tested on these twins (numbers: exact line, categories: one-to-one level map), 5. repeat.
usage: al5.py [JOBS] [T-S,T-S,..]  -> scratch/links/al5.pkl"""
import sys,time,pickle,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from joblib import Parallel,delayed
from src.data import read_table
from scratch.donorlink.sialign2 import apply
P=pickle.load(open('scratch/donorlink/vs/sial4.pkl','rb'));LAT=pickle.load(open('scratch/links/lattice.pkl','rb'))
def half(T,c,x):
    """half the rounding step of a column (in its own units)"""
    g=LAT[T,c][0]
    if g is not None:return g[0]/2
    d=np.diff(np.unique(x));d=d[d>1.5e-6];s=np.sort(d)[:5]
    return max(1e-6,np.median(s)/2) if len(s) else 1e-6
def ransac(u,v,hu,hv,rg,it=3000,amax=(.5,2.)):
    """line through candidate pairs (u[i], v[i]); returns share of inliers, a, b, inlier mask"""
    n=len(u);best=(0,0.,0.);sp=np.quantile(u,.95)-np.quantile(u,.05)
    if n<8 or sp<=0:return None
    p=rg.integers(0,n,it);q=rg.integers(0,n,it);dv=v[p]-v[q];ok=np.abs(dv)>1e-9;p,q,dv=p[ok],q[ok],dv[ok];a=(u[p]-u[q])/dv;b=u[p]-a*v[p];ok=(np.abs(a)>amax[0])&(np.abs(a)<amax[1]);a,b=a[ok],b[ok]
    if not len(a):return None
    # distinct (u,v) points: a frequent value must not decide alone
    pt,w=np.unique(np.round(np.c_[u,v],6),axis=0,return_counts=True);w=np.sqrt(w)
    tol=lambda a:hu+np.abs(a)*hv+2e-6
    for i in range(0,len(a),500):
        R=np.abs(pt[None,:,0]-a[i:i+500,None]*pt[None,:,1]-b[i:i+500,None]);k=((R<=1.6*tol(a[i:i+500])[:,None])*w).sum(1);j=k.argmax()
        if k[j]>best[0]:best=(k[j],a[i+j],b[i+j])
    a,b=best[1:]
    for f in(1.6,1.4,1.2,1.1,1.1):
        r=u-a*v-b;g=np.abs(r)<=f*tol(a)
        if g.sum()<4 or np.ptp(v[g])<1e-9:return None
        a,b=np.polyfit(v[g],u[g],1);r=u[g]-a*v[g]-b;b+=(r.max()+r.min())/2
    r=u-a*v-b;g=np.abs(r)<=1.15*tol(a);return g.mean(),a,b,g,len(np.unique(np.round(u[g],6)))
def enc(A,c):return A[c].astype(str).to_numpy()
def load(T):t=read_table(T);y=np.asarray(t.y);return t,y,t.x[y==0].reset_index(drop=True)
def cand(A,B,num,cat,tolf,cap=400000):
    """pairs (i, j) that agree in all columns: num = [(c, e, a, b, tol)], cat = [(c, e, map)] with unknown levels as agreement"""
    n,m=len(A),len(B);U=[A[c].to_numpy(float) for c,*_ in num];V=[a*B[e].to_numpy(float)+b for _,e,a,b,_ in num];C=[]
    for c,e,mp in cat:
        lv={l:i for i,l in enumerate(sorted(set(mp.values())))};x=np.array([lv.get(k,-1) for k in enc(A,c)]);z=np.array([lv.get(mp.get(k),-1) for k in enc(B,e)]);C.append((x,z))
    I,J=[],[]
    for s in range(0,n,300):
        ok=np.ones((min(300,n-s),m),bool)
        for (c,e,a,b,t),u,v in zip(num,U,V):ok&=np.abs(u[s:s+300,None]-v[None])<=t*tolf
        for x,z in C:ok&=(x[s:s+300,None]==z[None])|(x[s:s+300,None]<0)|(z[None]<0)
        i,j=np.nonzero(ok);I.append(i+s);J.append(j)
    return np.concatenate(I),np.concatenate(J)
def pair(T,S,verbose=False):
    m=P.get((T,S));t0=time.time()
    if m is None:return T,S,None
    (t,yt,A),(s,ys,B)=load(T),load(S);rg=np.random.default_rng(0);sp={c:np.quantile(A[c],.95)-np.quantile(A[c],.05) for c in t.num};hA={c:half(T,c,A[c]) for c in t.num};hB={e:half(S,e,B[e]) for e in s.num}
    num=[];cat=[]
    for r in m['cols']:
        if r['num']:
            # linear form of the rough map
            Z=apply(dict(cols=[r]),B)[r['a']].to_numpy(float);v=B[r['b']].to_numpy(float);a,b=np.polyfit(v,Z,1);num.append((r['a'],r['b'],a,b,.03*sp[r['a']]))
        else:
            Z=apply(dict(cols=[r]),B)[r['a']];e=enc(B,r['b']);mp={}
            for k,z in zip(e,Z):mp[k]=None if z is None else str(z)
            cat.append((r['a'],r['b'],{k:z for k,z in mp.items() if z is not None}))
    I,J=cand(A,B,num,cat,1.);log=[f'rough candidates {len(I)} rows {len(set(I))}'];ex={}
    # rows with many partners (all-zero records and the like) say nothing about the lines
    def few(I,J,k):
        for q in(k,3*k,10*k,40*k,10**9):
            g=(np.bincount(I,minlength=len(A))[I]<=q)&(np.bincount(J,minlength=len(B))[J]<=q)
            if g.sum()>=60:break
        return I[g],J[g]
    I,J=few(I,J,3)
    if len(I)<8:return T,S,dict(log=log,num=[],cat=cat,n=0)
    if len(I)>60000:q=rg.choice(len(I),60000,replace=False);I,J=I[q],J[q]
    sig=None;FI,FJ=I[:0],J[:0]
    for rnd in range(6):
        ex={}
        for c in t.num:
            u=A[c].to_numpy(float)[I]
            for e in s.num:
                if rnd==0 and not any(n[0]==c and n[1]==e for n in num):continue
                r=ransac(u,B[e].to_numpy(float)[J],hA[c],hB[e],rg)
                if r is None:continue
                # chance: the same with partners shuffled
                q=ransac(u,B[e].to_numpy(float)[rg.permutation(J)],hA[c],hB[e],rg,1000);z=q[0] if q else 0
                ex[c,e]=(r[0],z,r[1],r[2],hA[c]+abs(r[1])*hB[e]+2e-6,r[4],r[3])
        # one partner per column: the largest share above chance
        use=[];sc=sorted(ex,key=lambda k:-(ex[k][0]-ex[k][1]))
        for c,e in sc:
            v=ex[c,e]
            if v[0]-v[1]>(.10 if rnd==0 else .45) and v[5]>=4 and c not in [q[0] for q in use] and e not in [q[1] for q in use]:use.append((c,e,v[2],v[3],1.2*v[4]))
        log.append(f'round {rnd}: '+', '.join(f'{c}<-{e} {ex[c,e][0]:.2f}/{ex[c,e][1]:.2f} a {ex[c,e][2]:.5f} ({ex[c,e][5]} values)' for c,e,*_ in use))
        if not use:break
        if rnd:
            # categories: level map on the twins
            cat=[]
            for c in t.cat:
                x=enc(A,c)[I];bb=None
                for e in s.cat:
                    z=enc(B,e)[J];ct=pd.crosstab(z,x);mp={k:ct.columns[ct.loc[k].to_numpy().argmax()] for k in ct.index};ag=np.mean([mp[k]==q for k,q in zip(z,x)]);z0=z[rg.permutation(len(z))];c0=pd.crosstab(z0,x);a0=c0.max(1).sum()/len(x)
                    # both directions must hold, so that a coarse column cannot take a fine one
                    ag2=ct.max(0).sum()/len(x);k=(min(ag,ag2)-a0)
                    if bb is None or min(ag,ag2)>bb[0]:bb=(min(ag,ag2),a0,e,mp)
                if bb and bb[0]>.93 and bb[0]-bb[1]>.03:cat.append((c,bb[2],bb[3],bb[0],bb[1]))
            log.append('   categories: '+', '.join(f'{c}<-{e} {a:.2f}/{z:.2f}' for c,e,_,a,z in cat))
        rest=[q for q in num if q[0] not in [u[0] for u in use] and q[1] not in [u[1] for u in use]] if rnd==0 else []
        I,J=cand(A,B,use+rest,[q[:3] for q in cat] if rnd else [],1.);num=use
        FI,FJ=I,J;I,J=few(I,J,1);log.append(f'   twins {len(FI)} rows {len(set(FI))} of {len(A)}, one-to-one {len(I)}')
        if len(I)<8:break
        k=(tuple(sorted((u[0],u[1]) for u in use)),tuple(sorted((q[0],q[1]) for q in cat)),len(FI))
        if rnd and k==sig:break
        sig=k
    return T,S,dict(log=log,num=num,cat=cat,I=FI,J=FJ,n=len(set(FI)),n1=len(I),nA=len(A),nB=len(B),sec=time.time()-t0)
if __name__=='__main__':
    K=[tuple(k.split('-')) for k in sys.argv[2].split(',')] if len(sys.argv)>2 else [k for k in P];R=Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv)>1 else 3)(delayed(pair)(*k) for k in K);O={}
    for T,S,o in R:
        O[T,S]=o;print(T,'<-',S,'' if o is None else f"twins {o['n']} | "+'\n    '.join(o['log']),flush=True)
    pickle.dump(O,open('scratch/links/al5.pkl' if len(sys.argv)<=2 else 'scratch/links/al5_part.pkl','wb'))
