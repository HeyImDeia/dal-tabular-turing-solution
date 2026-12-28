"""Alignment of table S to the columns, scales and levels of table T (same source, other random sample), third version: numbers are aligned by a line through the quantiles, every quantile weighted by its own standard error (heavy tails count little, spikes count much), outliers damped. Columns whose distributions still differ (KS distance against its sampling error) are left out before the level maps are made. Level maps, apply and the check as in sialign2. No record of S is compared with a record of T.
usage: sial3.py -> scratch/donorlink/vs/sial3.pkl {(T,S): dict(cols, auc, ..)} and a table"""
import sys,warnings,pickle;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from src.data import TABLES
from scratch.donorlink.fam import info
from scratch.donorlink.famap import match,scale
from scratch.donorlink.sialign2 import reals,apply,levels,auc2
def rscale(x,y,sg):
    y=y*sg;q=np.linspace(.02,.98,97);h=.02;Q=lambda v,p:np.quantile(v,np.clip(p,0,1));X,Y=Q(x,q),Q(y,q);sx=(Q(x,q+h)-Q(x,q-h))/(2*h);sy=(Q(y,q+h)-Q(y,q-h))/(2*h);k=np.sqrt(q*(1-q));ax,ay=k*sx/len(x)**.5,k*sy/len(y)**.5;iq=max(np.subtract(*Q(x,np.array([.75,.25]))),1e-3);d=np.subtract(*Q(y,np.array([.75,.25])));m=iq/d if d>1e-6 else 1.;o=np.median(x)-m*np.median(y);best=None
    for m0,o0 in((m,o),(1.,0.),tuple(np.polyfit(Y,X,1))):
        m,o=m0,o0
        for _ in range(25):
            s=np.sqrt(ax**2+(m*ay)**2+(3e-4*iq)**2);r=(X-m*Y-o)/s;w=np.minimum(1,2/np.maximum(np.abs(r),1e-9))/s**2;W=w.sum();mx,my=(w*X).sum()/W,(w*Y).sum()/W;v=(w*(Y-my)**2).sum();m=(w*(Y-my)*(X-mx)).sum()/v if v>0 else m;o=mx-m*my
        s=np.sqrt(ax**2+(m*ay)**2+(3e-4*iq)**2);c=np.minimum(((X-m*Y-o)/s)**2,16).mean()
        if m>0 and(best is None or c<best[0]):best=(c,m,o)
    return dict(kind='quant',m=float(best[1]),o=float(best[2]),tol=0.,ov=0.,sg=sg,chi=float(best[0]))
def ks(x,z):
    """KS distance in units of its standard error, ties within 1e-3 of the spread rounded away"""
    u=max(np.quantile(x,.9)-np.quantile(x,.1),1e-3)*4e-3;a,b=np.sort(np.round(x/u)),np.sort(np.round(z/u));v=np.unique(np.r_[a,b]);v=np.r_[v-.5,v+.5];v=v[np.argsort(v)]
    fa,fb=np.searchsorted(a,v,'right')/len(a),np.searchsorted(b,v,'right')/len(b);sm=lambda f:np.minimum(np.minimum(np.abs(f[1:-1]),9),9)
    lo=np.minimum.reduce([np.abs(fa[2:-2]-fb[2+i:len(fb)-2+i]) for i in(-2,-1,0,1,2)]);return float(lo.max()/np.sqrt(1/len(a)+1/len(b)))
def pair(T,S,IT,IS,lim=2.2):
    M=match(IT,IS)
    if len(M)<4:return None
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
        A=RT[[r['a'] for r in cols]];B=apply(dict(cols=cols),RS)
        for r in cols:
            if r['num']:q=np.unique(np.quantile(A[r['a']],np.linspace(0,1,17)[1:-1]));e=1e-3*max(np.quantile(A[r['a']],.9)-np.quantile(A[r['a']],.1),1e-3);A=A.assign(**{r['a']:np.searchsorted(q,A[r['a']]+e)});B[r['a']]=np.searchsorted(q,B[r['a']]+e)
        a,im=auc2(A,B,tT.num);hist.append(round(a,3))
        if a<.55 or len(cols)==3:break
        w=max(im,key=im.get);drop.append(w);cols=[r for r in cols if r['a']!=w]
    return dict(T=T,S=S,cols=cols,full=full,auc=a,hist=hist,drop=drop,bad=bad,nT=len(RT),nS=len(RS),ncol=len(IT[2]))
if __name__=='__main__':
    I={v[0]:v for v in Parallel(n_jobs=5)(delayed(info)(T) for T in TABLES)};D=pickle.load(open('scratch/donorlink/vs/famap.pkl','rb'));P=[(a,b) for (a,b),o in D.items() if len(o)>=4];P=P+[(b,a) for a,b in P];R=[r for r in Parallel(n_jobs=5)(delayed(pair)(a,b,I[a],I[b]) for a,b in P) if r];pickle.dump({(r['T'],r['S']):r for r in R},open('scratch/donorlink/vs/sial3.pkl','wb'))
    for r in sorted(R,key=lambda r:(r['T'],-len(r['cols']))):
        if r['auc']<.62 and len(r['cols'])>=4:print(f"{r['T']} ({r['nT']}r {r['ncol']}c) <- {r['S']} ({r['nS']}r): {len(r['cols'])} columns, AUC {r['auc']:.3f} (first {r['hist'][0]}), dropped {r['drop']}, numbers off {r['bad']}")
