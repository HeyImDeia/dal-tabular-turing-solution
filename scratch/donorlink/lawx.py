"""Second set of exact arithmetic checks, found on the reference reals of each table (see lawmine*.py, tiemine*.py, entmine.py, modfit*.py; no labels and no test rows were used to find them).
Many columns are statistics of one hidden sample of n small integers: count, sum/mean, SD, standard error, skewness, kurtosis, number of distinct values, Shannon entropy, rates k/n, and "j - p*n" columns (observed minus expected count).
A column of the last kind determines n on its own, so every such column yields its own n and rows assembled from several source records show several different n.
lawx(t, ref, x) -> DataFrame (units of each column = lattice steps above the minimum of the reference reals)"""
import warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from functools import lru_cache
from src.features.lattice import estimate
from src.structure import rate_ok
@lru_cache(None)
def _parts(n,m):
    if n==0:return ((),)
    return tuple((k,)+r for k in range(min(n,m),0,-1) for r in _parts(n-k,k))
@lru_cache(None)
def entset(n):
    """sorted entropies (nats) of all partitions of n with their numbers of parts"""
    P=_parts(n,n);h=np.array([np.log(n)-sum(c*np.log(c) for c in p)/n for p in P]);k=np.array([len(p) for p in P]);o=np.argsort(h);return h[o],k[o]
NMAX=26
def ent_ok(h,n,tol,k=None):
    """is entropy h (nats) possible for n items (in k classes)? exact below NMAX items, otherwise bounds only"""
    n=np.asarray(n).astype(int);ok=np.zeros(len(h),bool);kk=None if k is None else np.asarray(k).astype(int)
    for v in np.unique(n):
        i=np.flatnonzero(n==v)
        if v<1:continue
        if v<=NMAX:
            H,K=entset(int(v))
            if kk is None:j=np.searchsorted(H,h[i]).clip(1,len(H)-1) if len(H)>1 else np.zeros(len(i),int);ok[i]=np.minimum(np.abs(H[j]-h[i]),np.abs(H[np.maximum(j-1,0)]-h[i]))<=tol
            else:
                for u in np.unique(kk[i]):
                    q=i[kk[i]==u];G=H[K==u]
                    if len(G):j=np.searchsorted(G,h[q]).clip(0,len(G)-1);ok[q]=np.minimum(np.abs(G[j]-h[q]),np.abs(G[np.maximum(j-1,0)]-h[q]))<=tol
        else:lo,hi=ent_bounds(np.full(len(i),v),None if kk is None else kk[i]);ok[i]=(h[i]>=lo-tol)&(h[i]<=hi+tol)
    return ok
def ent_bounds(n,k=None):
    n=np.maximum(np.asarray(n,float),1)
    if k is None:return np.zeros(len(n)),np.log(n)
    k=np.clip(np.asarray(k,float),1,n);b=n-k+1;lo=np.log(n)-b*np.log(b)/n;q=np.floor(n/k);r=n-q*k;hi=np.log(n)-(r*(q+1)*np.log(q+1)+(k-r)*q*np.log(np.maximum(q,1)))/n;return lo,hi
def modres(a,c,A,B,n):
    """distance of a from the lattice c + A*j + B*n"""
    z=a-c-B*n;return np.abs(z-A*np.rint(z/A))
def n_of(a,c,A,B,nmax=400,tol=1.2):
    """the count implied by a 'j - p*n' column alone, and its residual"""
    n=np.arange(5,nmax+1);r=np.full(len(a),np.inf);b=np.zeros(len(a))
    for s in range(0,len(a),4000):e=modres(a[s:s+4000,None],c,A,B,n[None]);g=e<=tol;j=np.where(g.any(1),g.argmax(1),e.argmin(1));b[s:s+4000]=n[j];r[s:s+4000]=e[np.arange(len(j)),j]
    return b,r
def moments(n,S,sd=None,sds=1.,sk=None,sks=1.,ku=None,kus=1.,qmax=None):
    """flags (sd, skewness, kurtosis) impossible for n integers with sum S. sd given: Q is the nearest admissible integer. tolerance half a unit of each scale"""
    n,S=np.asarray(n,float),np.asarray(S,float);m=S/n;Q=(n-1)*(sd/sds)**2+S*S/n;Q=2*np.rint((Q-S)/2)+S;v=np.maximum((Q-S*S/n)/(n-1),0);s=np.sqrt(v);b1=(np.abs(s*sds-sd)>.501+1e-6*sd)|(n<2);out=[b1];C=None
    if sk is not None:
        u=np.maximum(s,1e-9)**3*(n-1)*(n-2)/n;C0=sk/sks*u+3*m*Q-2*n*m**3;C=6*np.rint((C0-S)/6)+S;out.append(np.where(s<1e-9,np.abs(sk)>.51,np.abs(C-C0)>.501/sks*u+1e-6*np.abs(C0)+1e-7))
    if ku is not None:
        u=np.maximum(s,1e-9)**4*(n-1)*(n-2)*(n-3)/(n*(n+1));M=(ku/kus+3*(n-1)**2/((n-2)*(n-3)))*u
        if C is None:out.append(np.zeros(len(n),bool))
        else:F0=M+4*m*C-6*m*m*Q+3*n*m**4;F=12*np.rint((F0-Q)/12)+Q;out.append(np.where(s<1e-9,np.abs(ku)>.51,np.abs(F-F0)>.501/kus*u+1e-6*np.abs(F0)+1e-7))
    return out
SHARED={'T04':[(11,21,240)],'T27':[(2,8,240)],'T19':[(5,7,240)]}
def common(a,b,nx,s=10000):
    """smallest n<=nx with both a and b = round(s*k/n), else inf"""
    n=np.arange(1,nx+1);r=np.full(len(a),np.inf);a,b=a.astype(np.int64),b.astype(np.int64)
    for i in range(0,len(a),8000):ok=rate_ok(a[i:i+8000,None],n[None],s)&rate_ok(b[i:i+8000,None],n[None],s);r[i:i+8000]=np.where(ok.any(1),n[ok.argmax(1)],np.inf)
    return r
sl=lambda z,c=8.:np.sign(z)*np.minimum(np.log1p(np.abs(z)),c)
def lawx(t,ref,x):
    nm=t.name;U={};N=len(x)
    for c in t.num:
        v=t.x[c].to_numpy(float)[ref];g=estimate(v)
        if g.support>=.95:d0,_=g.decode(v);d,_=g.decode(x[c].to_numpy(float));U[int(c[1:])]=(d-d0.min()).astype(float)
    o={};fl=lambda z:np.asarray(z,float);lr=lambda a,b:np.clip(np.log(np.maximum(a,1)/np.maximum(b,1)),-4,4)
    if nm=='T21':
        n=U[3]+8;P={2:(-696.36,13480.8210,-3199.9147),9:(-1095.410,2544.4230,-435.7016),10:(-44.988,2006.9602,-673.0920)};nn={}
        for a,(c,A,B) in P.items():r=modres(U[a],c,A,B,n);o[f'mod{a}']=fl(r>1.6);m,_=n_of(U[a],c,A,B);nn[a]=m;o[f'dn{a}']=lr(m,n)
        for a,b in((2,9),(2,10),(9,10)):o[f'same{a}_{b}']=fl(nn[a]!=nn[b])
        h=(U[4]+6210.9)/1e4;k=U[6]+2;o['ent']=fl(~ent_ok(h,n,1.2e-4,k));lo,hi=ent_bounds(n,k);o['entpos']=np.clip((h-lo)/np.maximum(hi-lo,.02),-2,3)
        S=np.rint((U[12]-357872)/501021.6*n);z=np.abs(U[12]-357872-S*501021.6/n);o['meanbad']=fl(z>1.2)
        sk,ku=(U[14]-565685)/1e5,(U[11]-28000)/1e4;o['momsk']=fl(~skku_ok(n,S,sk,.6e-5,ku,.6e-4))
    if nm=='T31':
        n=U[10]+7;P={6:(132.81,508.8836,-87.1391),9:(-12.94,200.6960,-67.3097)};nn={}
        for a,(c,A,B) in P.items():r=modres(U[a],c,A,B,n);o[f'mod{a}']=fl(r>1.8);m,_=n_of(U[a],c,A,B);nn[a]=m;o[f'dn{a}']=lr(m,n);o[f'share{a}']=np.clip((U[a]-c-B*n)/A-(42 if a==6 else 79),-20,60)/np.maximum(n,1)
        o['same6_9']=fl(nn[6]!=nn[9]);h=U[3]/1e3;k=U[5]+1;o['ent']=fl(~ent_ok(h,n,.8e-3,k));lo,hi=ent_bounds(n,k);o['entpos']=np.clip((h-lo)/np.maximum(hi-lo,.02),-2,3)
    if nm=='T26':
        n1,r1=n_of(U[1],11864.175,25444.2204,-4357.0125,300);o['mod1']=fl(r1>1.6);sc=501021.6;X,D=U[10]+4,U[11]+8;n2=1+np.rint(10*X/np.maximum(D,.5));n2=np.where((U[11]>=0)&(X>0),n2.clip(2,400),2);err=lambda n:np.abs(D-10*X/np.maximum(n-1,1));o['ratio']=fl(err(n2)>1.2);o['ration']=fl(err(n1)>1.2);o['dn_ratio']=lr(1+10*X/np.maximum(D,.5),n1)
        S=np.rint((U[4]/sc-5/6)*n1);o['meanbad']=fl(np.abs(U[4]-(S/n1+5/6)*sc)>1.2);b=moments(n1,S,U[7]*10/sc*1e6,1e6);sdu=U[7]
        Q=(n1-1)*(U[7]*10/sc)**2+S*S/n1;Q=2*np.rint((Q-S)/2)+S;s_=np.sqrt(np.maximum((Q-S*S/n1)/np.maximum(n1-1,1),0));o['sdbad']=fl(np.abs(s_*sc/10-U[7])>1.1)
        n3=nmom26(U[4],U[7],U[12]);o['mom']=fl(n3[0]==0);hit=np.array([a in b_ for a,b_ in zip(n1.astype(int),n3[1])]);o['mom1']=fl(~hit);o['dn_mom']=np.array([0. if not len(b_) else np.log(min(b_,key=lambda q:abs(np.log(q/a)))/a) for a,b_ in zip(n1,n3[1])]).clip(-4,4);o['mom2']=fl(~np.array([a in b_ for a,b_ in zip(n2.astype(int),n3[1])]))
        h=U[8]/1e4;o['ent1']=fl(~ent_ok(h,n1,1.2e-4));o['ent2']=fl(~ent_ok(h,np.maximum(n2,1),1.2e-4));o['entrel']=np.clip(h/np.log(np.maximum(n1,2)),0,3)
        q,R=(U[3]+9)/10,U[9]+1;n_=np.maximum(n1-1,1);lo,hi=(q-.0502).clip(0)**2*n_,(q+.0502)**2*n_;z=np.ceil((lo-X)/2-1e-9)*2+X;o['ssdlo']=fl(hi<X*X/n_-1e-6);o['ssdhi']=fl(lo>X*np.minimum(R,X)+1e-6);o['range']=fl(R>X);o['rmspos']=np.clip(np.log((q*q*n_+1)/(R*R+1)),-4,6);n_=np.maximum(n2-1,1);o['ssdhi2']=fl((q-.0502).clip(0)**2*n_>X*np.minimum(R,X)+1e-6)
    if nm=='T19':
        n=U[8]+4;q=lambda s,e:(10*s/np.maximum(e,1))**2;tol=lambda m:.5+.05*np.sqrt(np.maximum(m,0))+1e-6
        for a,b in((9,12),(11,16)):o[f'se{a}']=fl(np.abs(U[b]-.1*np.sqrt(np.maximum(n,1))*U[a])>tol(n)+.01);m=np.rint(q(U[b],U[a]));o[f'root{a}']=fl(np.abs(U[b]-.1*np.sqrt(np.maximum(m,1))*U[a])>tol(m)+.01);o[f'dn{a}']=np.where(U[a]>0,lr(q(U[b],U[a]),n),0)
        o['same']=np.where((U[9]>0)&(U[11]>0),lr(q(U[12],U[9]),q(U[16],U[11])),0)
    if nm=='T09':
        n=1+np.rint((U[14]+1)*1e5/np.maximum(U[4]+4348,1));m=np.rint((10*U[20]/np.maximum(U[8],1))**2);tol=lambda n:.51+.05*np.sqrt(np.maximum(n,0));o['se']=fl(np.abs(U[20]-.1*np.sqrt(np.maximum(n,1))*U[8])>tol(n));o['root']=fl(np.abs(U[20]-.1*np.sqrt(np.maximum(m,1))*U[8])>tol(m));o['dn']=lr(m,n)
        for c,s in((5,10000),(12,100000),(22,100000)):o[f'rr{c}']=fl(~rate_ok(U[c],np.maximum(m,1).astype(np.int64),s))
    if nm=='T20':
        n=U[8]+6;q=1000*(U[11]+6)/n;o['avg']=fl(np.abs(U[1]+1000-q)>.51);o['avgd']=sl(U[1]+1000-q)
    if nm=='T28':
        n=U[1]+8;K=n*(U[6]+1556)/1000;o['tot']=sl(U[4]+14-K);o['totneg']=fl(U[4]+14-K<-.6)
    if nm=='T34':
        n,S=U[2]+6,U[9]+6;b=moments(n,S,U[15],1e4,U[11]-374,1e3,U[14]-280,1e2);o['momsd'],o['momsk'],o['momku']=map(fl,b);o['ssd']=fl(~rate_ok((U[7]+21).astype(np.int64),np.maximum(n-1,1).astype(np.int64),10000));s=U[15]/1e4;m=S/n;o['cv']=np.clip(np.log((s+.05)/np.maximum(m-1+.05,.05)),-5,5);mx=U[8]+1;o['maxmean']=fl(mx<np.ceil(m-1e-9));o['maxsd']=fl(s**2*(n-1)>(mx-1)*(S-n)+.6);o['maxsum']=fl(mx-1>S-n+.5)
    for a,b,nx in SHARED.get(nm,[]):n=common(U[a],U[b],nx);o[f'den{a}_{b}']=fl(np.isfinite(n));o[f'dlow{a}_{b}']=np.where(np.isfinite(n),np.log(np.minimum(n,1e4)),0)
    return pd.DataFrame({f'x_{k}':np.nan_to_num(np.asarray(v,float),posinf=12,neginf=-12) for k,v in o.items()},index=x.index)
def nmom26(u,v,w):
    """T26: all counts 6..300 for which mean, SD and kurtosis can come from the same integer sample"""
    sc=501021.6;ct=np.arange(6,301).astype(float);out=[]
    for a in range(0,len(u),2000):
        U_,V,W=u[a:a+2000,None],v[a:a+2000,None],w[a:a+2000,None];S=np.rint((U_/sc-5/6)*ct);k=np.abs(U_-(S/ct+5/6)*sc)<=1.1;i,j=np.nonzero(k);n,s=ct[j],S[i,j];q=(V[i,0]*10/sc)**2*(n-1)+s*s/n;q=2*np.rint((q-s)/2)+s;var=np.maximum((q-s*s/n)/(n-1),0);ok=(np.abs(np.sqrt(var)*sc/10-V[i,0])<=1.1)&(q>=np.abs(s))
        kk=W[i,0]/1e4-10/3;f=(n-1)*(n-2)*(n-3)/(n*(n+1))*var**2;M=(kk+3*(n-1)**2/((n-2)*(n-3)))*f;tol=1.1e-4*f
        # sum of cubes is unknown: F - 4 m C with F = q mod 12 and C = s mod 6
        m=s/n;R=M+6*m*m*q*(-1)+3*n*m**4;g=np.zeros(len(n),bool);den=n;z=R*den;step=np.gcd((12*n).astype(np.int64),(24*np.abs(s)).astype(np.int64)).astype(float);step=np.where(step==0,12*n,step);r0=q*den-4*s*s;d=(z-r0)/step;g=np.abs(d-np.rint(d))*step<=tol*den+1e-3;zero=var<1e-12;g=np.where(zero,np.abs(kk)<=1.1e-4+1e-9,g);ok&=g;L=[[] for _ in range(len(U_))]
        for p,c in zip(i[ok],n[ok]):L[p].append(int(c))
        out+=L
    return np.array([len(z) for z in out]),out
def skku_ok(n,S,sk,tsk,ku,tku,qcap=4000):
    """does an integer sample with count n, sum S, skewness sk and excess kurtosis ku exist? searches the sum of squares Q"""
    n,S=np.asarray(n,float),np.asarray(S,float);ok=(np.abs(sk)<=2*tsk)&(np.abs(ku)<=2*tku)&(S%n==0);R=np.abs(S);lo=np.ceil(S*S/n+1e-9);lo=lo+((lo-S)%2);J=np.arange(0,400)
    for a in range(0,len(n),500):
        i=slice(a,a+500);n_,S_,m=n[i,None],S[i,None],S[i,None]/n[i,None];Q=lo[i,None]+2*J[None];v=(Q-S_*S_/n_)/(n_-1);s=np.sqrt(np.maximum(v,1e-12));u=s**3*(n_-1)*(n_-2)/n_;C0=sk[i,None]*u+3*m*Q-2*n_*m**3;C=6*np.rint((C0-S_)/6)+S_;g=(v>1e-9)&(np.abs(C-C0)<=tsk*u+1e-6*np.abs(C0)+1e-7);u4=s**4*(n_-1)*(n_-2)*(n_-3)/(n_*(n_+1));F0=(ku[i,None]+3*(n_-1)**2/((n_-2)*(n_-3)))*u4+4*m*C-6*m*m*Q+3*n_*m**4;F=12*np.rint((F0-Q)/12)+Q;g&=np.abs(F-F0)<=tku*u4+1e-6*np.abs(F0)+1e-7;ok[i]|=g.any(1)
    return ok
