"""Column maps inside table families: extends the matches of fam.py (sign flips, columns whose marginals differ a little but whose associations with the matched columns agree) and puts numbers of two tables on one scale. Then the overlap: share of rows of A whose uncommon numbers reappear jointly in B (at least two aligned numeric columns with values that are rare in B, same record), against the chance level from shuffled pairs of columns.
usage: famap.py -> scratch/donorlink/vs/famap.pkl (dict (A,B) -> list of column maps) and a table"""
import sys,warnings,pickle;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from scipy.optimize import linear_sum_assignment
from src.data import TABLES,read_table
from scratch.donorlink.latt import grid
from scratch.donorlink.fam import info,dist
Q=np.linspace(.02,.98,25)
def reals(T):t=read_table(T);return t,t.x[np.asarray(t.y)==0].reset_index(drop=True)
def ndist(p,q):
    a,b=p[1],q[1];d=np.abs(a-b).mean(),np.abs(a+b[::-1]).mean();k=int(d[1]<d[0]-.02);return d[k]+2*abs(p[2]-q[2]),-1 if k else 1
def match(a,b):
    """a, b = info tuples; list of (column a, column b, sign)"""
    na,nb=len(a[2]),len(b[2]);D=np.full((na,nb),9.);G=np.ones((na,nb),int)
    for i,c in enumerate(a[2]):
        for j,e in enumerate(b[2]):
            p,q=a[3][c],b[3][e]
            if p[0]!=q[0]:continue
            if p[0]=='n':D[i,j],G[i,j]=ndist(p,q)
            else:D[i,j]=dist(p,q,0,0)
    i,j=linear_sum_assignment(np.minimum(D,.6));ok=D[i,j]<.08;S=[(x,y) for x,y in zip(i[ok],j[ok])]
    for _ in range(6):
        if len(S)<3:break
        I=np.array([x for x,_ in S]);J=np.array([y for _,y in S]);N=np.zeros((na,nb))
        for x in range(na):
            for y in range(nb):
                u,v=a[4][x,I],b[4][y,J];k=(I!=x)&(J!=y);w=np.maximum(u,v)[k]+.02;N[x,y]=(np.abs(u-v)[k]*w).sum()/w.sum()
        s=np.minimum(D,.6)+4*N;i,j=linear_sum_assignment(s);ok=(D[i,j]<.22)&(N[i,j]<.035);S2=[(x,y) for x,y in zip(i[ok],j[ok])]
        if S2==S:break
        S=S2
    return [(a[2][x],b[2][y],int(G[x,y]),float(D[x,y])) for x,y in S]
def scale(x,y,sg):
    """linear map (m, o) with y*m+o on the scale of x; exact on the grids when both have one, else from quantiles. Returns m, o, tolerance, kind"""
    y=y*sg;gx,gy=grid(x),grid(y);q=np.linspace(.03,.97,60);X,Y=np.quantile(x,q),np.quantile(y,q);w=np.ones(60);m=np.polyfit(Y,X,1)[0]
    if gx is not None and gy is not None and gx[0]>5e-5 and gy[0]>5e-5:
        r=m*gy[0]/gx[0];u=min((1,10,100,.1,.01,2,.5,5,.2,20,.05,4,.25,1000,.001),key=lambda v:abs(np.log(r/v)))
        if abs(np.log(r/u))<.25:
            m2=u*gx[0]/gy[0];kx=np.round((x-gx[1])/gx[0]).astype('i8');ky=np.round((y*m2)/gx[0]*max(1/u,1)).astype('i8')
            f=max(1,int(round(1/u))) if u<1 else 1;Kx=kx*f;Ky=np.round((y-gy[1])/gy[0]).astype('i8')*max(1,int(round(u)));vx,cx=np.unique(Kx,return_counts=True);vy,cy=np.unique(Ky,return_counts=True);tx=vx[np.argsort(-cx)[:60]];ty=vy[np.argsort(-cy)[:60]];off=np.unique((tx[:,None]-ty[None]).ravel());px=dict(zip(vx,cx/len(x)));med=np.median(Kx)-np.median(Ky);span=np.quantile(Kx,.9)-np.quantile(Kx,.1);off=off[np.abs(off-med)<=max(3,.35*span)];best=(0,0)
            for h in off:
                s=sum(min(px.get(v+h,0),c/len(y)) for v,c in zip(vy,cy));best=max(best,(s,h))
            un=gx[0]/f;h=best[1];return dict(kind='grid',m=float(un*max(1,int(round(u)))/gy[0]),o=float(gx[1]+h*un-gy[1]*un*max(1,int(round(u)))/gy[0]),tol=float(un*f*.5+1e-6),ov=float(best[0]),sg=sg)
    o=np.polyfit(Y,X,1);return dict(kind='linear',m=float(o[0]),o=float(o[1]),tol=0.,ov=0.,sg=sg)
def one(A,B,IA,IB):
    M=match(IA,IB)
    if len(M)<4:return A,B,[],None
    ta,RA=reals(A);tb,RB=reals(B);o=[]
    for c,e,sg,d in M:
        r=dict(a=c,b=e,d=d,num=c in ta.num)
        if c in ta.num:r.update(scale(RA[c].to_numpy(float),RB[e].to_numpy(float),sg))
        o.append(r)
    # overlap on pairs of exactly aligned numeric columns
    g=[r for r in o if r['num'] and r['kind']=='grid' and r['ov']>.15];hit=nul=np.nan;n=0
    if len(g)>=2:
        ka,kb=[],[]
        for r in g:
            x=RA[r['a']].to_numpy(float);z=RB[r['b']].to_numpy(float)*r['sg']*r['m']+r['o'];u=r['tol']*2;a,b=np.round(x/u),np.round(z/u);v,c=np.unique(b,return_counts=True);cm=dict(zip(v,c/len(b)));ra=np.array([cm.get(q,0) for q in a]);ka.append(np.where(ra<.02,a,np.nan));kb.append(b)
        ka,kb=np.column_stack(ka),np.column_stack(kb);n=len(ka);rng=np.random.default_rng(0)
        def best(ka,kb):
            m=np.zeros(len(ka),int)
            for i in range(0,len(ka),400):m[i:i+400]=(ka[i:i+400,None]==kb[None]).sum(2).max(1)
            return m
        need=2 if len(g)<6 else 3;hit=(best(ka,kb)>=need).mean();nul=(best(ka,np.column_stack([rng.permutation(kb[:,q]) for q in range(kb.shape[1])]))>=need).mean()
    return A,B,o,(len(g),hit,nul)
if __name__=='__main__':
    I={v[0]:v for v in Parallel(n_jobs=6)(delayed(info)(T) for T in TABLES)};D=pd.read_pickle('scratch/donorlink/vs/fam.pkl');P=[(r.A,r.B) for _,r in D[(D.cols>=3)&(D.cos>.85)].iterrows()];R=Parallel(n_jobs=6)(delayed(one)(a,b,I[a],I[b]) for a,b in P);pickle.dump({(a,b):o for a,b,o,_ in R},open('scratch/donorlink/vs/famap.pkl','wb'));R.sort(key=lambda r:-len(r[2])/min(len(I[r[0]][2]),len(I[r[1]][2])))
    for a,b,o,v in R:
        k=len(o)/min(len(I[a][2]),len(I[b][2]))
        if len(o)>=4 and k>.35:print(f'{a}({len(I[a][2])}c {I[a][1]}r) {b}({len(I[b][2])}c {I[b][1]}r) matched {len(o)} ({sum(r["num"] for r in o)} num, {sum(r.get("sg",1)<0 for r in o)} flipped) exact grids {v[0]} overlap {v[1]:.3f} chance {v[2]:.3f}')
