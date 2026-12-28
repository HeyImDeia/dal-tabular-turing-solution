"""Alignment of sister tables, fourth version: as sial3.py, but the column match also compares signed rank correlations between the numbers (sial3 paired columns with similar marginals and wrong signs), and columns that fail the joint check are tried again at the end.
usage: sial4.py -> scratch/donorlink/vs/sial4.pkl {(T,S): dict(cols, auc, ..)} and a table"""
import sys,warnings,pickle;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from scipy.optimize import linear_sum_assignment
from src.data import TABLES
from scratch.donorlink.fam import info,dist
from scratch.donorlink.famap import match,scale,ndist
from scratch.donorlink.sialign2 import reals,apply,levels,auc2
from scratch.donorlink.sial3 import rscale,ks
def rho(T):
    t,R=reals(T);num=[c for c in R if c in t.num];return num,R[num].astype(float).corr('spearman').to_numpy()
def match2(a,b,ra,rb):
    """a, b = info tuples, ra, rb = (numeric columns, rank correlations)"""
    S=[(a[2].index(c),b[2].index(e)) for c,e,sg,d in match(a,b)];na,nb=len(a[2]),len(b[2]);D=np.full((na,nb),9.);G=np.ones((na,nb),int);D2=np.full((na,nb,2),9.);ia={c:i for i,c in enumerate(ra[0])};ib={c:i for i,c in enumerate(rb[0])}
    for i,c in enumerate(a[2]):
        for j,e in enumerate(b[2]):
            p,q=a[3][c],b[3][e]
            if p[0]!=q[0]:continue
            if p[0]=='n':u,v=p[1],q[1];s=2*abs(p[2]-q[2]);D2[i,j]=np.abs(u-v).mean()+s,np.abs(u+v[::-1]).mean()+s
            else:D2[i,j]=dist(p,q,0,0),9.
    sgn={(x,y):(1 if D2[x,y,0]<=D2[x,y,1] else -1) for x,y in S};hist=set()
    for _ in range(10):
        if len(S)<3:break
        I=np.array([x for x,_ in S]);J=np.array([y for _,y in S]);C=np.full((na,nb),99.);Gs=np.ones((na,nb),int);ok=np.zeros((na,nb),bool);nn=[(ia[a[2][x]],ib[b[2][y]],sgn[(x,y)],x,y) for x,y in S if a[2][x] in ia and b[2][y] in ib]
        for x in range(na):
            for y in range(nb):
                if D2[x,y].min()>=.3:continue
                u,v=a[4][x,I],b[4][y,J];k=(I!=x)&(J!=y);w=np.maximum(u,v)[k]+.02;N=(np.abs(u-v)[k]*w).sum()/w.sum()
                if a[2][x] in ia:
                    z=[(ra[1][ia[a[2][x]],i],s*rb[1][ib[b[2][y]],j]) for i,j,s,x2,y2 in nn if x2!=x and y2!=y]
                    if z:z=np.array(z);w=np.abs(z).max(1)+.05;h=[(np.abs(z[:,0]-s*z[:,1])*w).sum()/w.sum() for s in(1,-1)]
                    else:h=[.05,.05]
                    c=[D2[x,y,0]+1.5*h[0],D2[x,y,1]+1.5*h[1]];s=int(c[1]<c[0]);C[x,y]=c[s]+4*N;Gs[x,y]=-1 if s else 1;ok[x,y]=D2[x,y,s]<.25 and h[s]<.09 and N<.045
                else:C[x,y]=D2[x,y,0]+4*N;ok[x,y]=D2[x,y,0]<.22 and N<.035
        i,j=linear_sum_assignment(np.minimum(C,5)+(~ok)*2.);S2=[(x,y) for x,y in zip(i,j) if ok[x,y]];sgn={(x,y):Gs[x,y] for x,y in S2};k=tuple(S2)
        if k in hist:S=S2;break
        hist.add(k);S=S2
    return [(a[2][x],b[2][y],int(sgn[(x,y)]),float(C[x,y]) if len(S)>=3 else 0.) for x,y in S]
def check(cols,RT,RS,num):
    A=RT[[r['a'] for r in cols]].copy();B=apply(dict(cols=cols),RS)
    for r in cols:
        if r['num']:q=np.unique(np.quantile(A[r['a']],np.linspace(0,1,17)[1:-1]));e=1e-3*max(np.quantile(A[r['a']],.9)-np.quantile(A[r['a']],.1),1e-3);A[r['a']]=np.searchsorted(q,A[r['a']]+e);B[r['a']]=np.searchsorted(q,B[r['a']]+e)
    return auc2(A,B,num)
def pair(T,S,IT,IS,rT,rS,lim=2.2,goal=.55):
    M=match2(IT,IS,rT,rS)
    if len(M)<3:return None
    tT,RT=reals(T);tS,RS=reals(S);cols=[];bad=[]
    for c,e,sg,d in M:
        r=dict(a=c,b=e,d=d,num=c in tT.num,sg=1)
        if r['num']:
            x,y=RT[c].to_numpy(float),RS[e].to_numpy(float);o=[rscale(x,y,sg)];g=scale(x,y,sg)
            if g['kind']=='grid' and g['ov']>.15:o.append(g)
            for q in o:q['ks']=ks(x,y*q['sg']*q['m']+q['o'])
            g=min(o,key=lambda q:q['ks']-(.3 if q['kind']=='grid' else 0));r.update(g)
            if r['ks']>lim:bad.append((c,e,round(r['ks'],1)));continue
        cols.append(r)
    if len(cols)<3:return None
    cols=levels(RT,RS,cols);drop=[];hist=[];full=list(cols)
    while len(cols)>=3:
        a,im=check(cols,RT,RS,tT.num);hist.append(round(a,3))
        if a<goal or len(cols)==3:break
        w=max(im,key=im.get);drop.append(w);cols=[r for r in cols if r['a']!=w]
    # second chance: with the bad columns gone, make the level maps again and bring dropped columns back if the check still holds
    if drop and a<goal:
        for w in drop[::-1]:
            r=[dict(q) for q in full if q['a']==w][0];t=levels(RT,RS,[dict(q) for q in cols]+[r]);b,_=check(t,RT,RS,tT.num)
            if b<goal:cols=t;a=b
        drop=[w for w in drop if w not in [r['a'] for r in cols]]
    return dict(T=T,S=S,cols=cols,full=full,auc=a,hist=hist,drop=drop,bad=bad,nT=len(RT),nS=len(RS),ncol=len(IT[2]))
if __name__=='__main__':
    I={v[0]:v for v in Parallel(n_jobs=5)(delayed(info)(T) for T in TABLES)};H={T:rho(T) for T in TABLES};D=pickle.load(open('scratch/donorlink/vs/famap.pkl','rb'));P=[(a,b) for (a,b),o in D.items() if len(o)>=4];P=P+[(b,a) for a,b in P];R=[r for r in Parallel(n_jobs=6)(delayed(pair)(a,b,I[a],I[b],H[a],H[b]) for a,b in P) if r];pickle.dump({(r['T'],r['S']):r for r in R},open('scratch/donorlink/vs/sial4.pkl','wb'))
    for r in sorted(R,key=lambda r:(r['T'],-len(r['cols']))):
        if r['auc']<.62 and len(r['cols'])>=4:print(f"{r['T']} ({r['nT']}r {r['ncol']}c) <- {r['S']} ({r['nS']}r): {len(r['cols'])} columns, AUC {r['auc']:.3f} (first {r['hist'][0]}), left out {r['drop']}, numbers off {r['bad']}")
