"""Arithmetic-consistency features of any rows of a table (reals, simulator rows, test rows), fitted on the reference reals only. The checks come from src/structure.py, src/equations.py, src/moments.py, src/counts.py, scripts/row_constraints/rules.py and scripts/record_links/laws.py, split into single terms.
A real row satisfies all of them; a synthetic row breaks a check when the columns involved come from different source records, so the pattern of broken checks tells which columns were generated together.
lawfeats(t, ref, x) -> DataFrame with one row per row of x. Run as a script: rates per simulated generator next to labelled rows."""
import sys,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from src.structure import RATES,ROOT_PAIRS,COMMON,Measurements,rate_ok,root_error,moment_support,common_denominator
from src.moments import extra_moments
from src.counts import likelihood,feasible_sd
from src.features.lattice import estimate
from src.data import TABLES,read_table
from src.split import split
from scripts.row_constraints import rules as RU
from scripts.record_links.laws import VARIANCE,variance_bound
ORDER={'T05':[(19,9,0),(19,12,0),(12,13,0),(13,18,0),(9,18,0)],'T11':[(18,11,0),(11,16,0),(18,19,0)],'T19':[(13,1,0)],'T20':[(3,2,0)],'T27':[(2,8,1),(4,3,3)],'T28':[(3,12,0)],'T38':[(5,4,0),(5,9,0),(5,12,0)]}
class Fake:
    def __init__(s,t,x):s.x=x;s.num,s.cat,s.name,s.index=t.num,t.cat,t.name,t.index;s.y=np.zeros(len(x),int)
def joint_den(terms,vals,nmax=400):
    """does one denominator n<=nmax explain all rounded rates? returns the smallest such n (inf if none)"""
    n=np.arange(1,nmax+1);ok=np.ones((len(vals[0]),nmax),bool)
    for v,s in zip(vals,terms):ok&=rate_ok(v[:,None],n[None],s)
    r=ok.argmax(1)+1.;r[~ok.any(1)]=np.inf;return r
def lawfeats(t,ref,x,cref=None,skip=()):
    """t: Table, ref: row indices of the reference reals in t.x, x: frame with the table's columns, cref: rows used for categorical pairs and dependencies (default ref)"""
    N=len(t.x);X=pd.concat([t.x,x[list(t.x.columns)]],ignore_index=True);T=Fake(t,X);a=Measurements(T,ref);o={};nm=t.name;sg=lambda v,c=6.:np.clip(np.log1p(np.maximum(v,0)),0,c)
    if nm in RATES:
        k,off,terms=RATES[nm];n=a[k]+off;V=[a[c]-st for c,_,st in terms]
        for (c,sc,st),v in zip(terms,V):o[f'rate{c}']=(~rate_ok(v,n,sc)).astype(float)
        if len(terms)>1:
            nm_=int(min(600,max(60,np.quantile(n[ref],.98))));j=joint_den([q[1] for q in terms],V,nm_);o['jointden']=np.where(np.isfinite(j),0.,1.);o['jointgap']=np.where(np.isfinite(j),0,1)*0+np.clip(np.abs(np.log((j.clip(1,1e6))/np.maximum(n,1))),0,4)*np.isfinite(j)
    if nm in ROOT_PAIRS:
        p,q=ROOT_PAIRS[nm];e=root_error(a[p],a[q]);o['root']=(e>.50001).astype(float);o['rooterr']=np.clip(np.log1p(e),0,5);o['moments']=extra_moments(T,ref).astype(float)
    if nm in COMMON:
        k,terms=COMMON[nm];e=common_denominator(a[k],[(a[c],s) for c,s in terms]);o['denom']=np.clip(np.where(np.isfinite(e),e,12),0,12)
        for c,s in terms:o[f'den{c}']=np.clip(np.where(np.isfinite(z:=common_denominator(a[k],[(a[c],s)])),z,12),0,12)
    if nm=='T09':
        avg=np.maximum(a[4]+4348,1);tot=a[14]+1;n=1+np.rint(tot*100000/avg).astype(np.int64);o['span']=((n<2)|(np.abs(avg*(n-1)-100000*tot)*2>n-1)).astype(float)
        for c,s in((5,10000),(12,100000),(22,100000)):o[f'rate{c}']=(~rate_ok(a[c],n,s)).astype(float)
        j=joint_den([10000,100000,100000],[a[5],a[12],a[22]],600);o['jointden']=1.-np.isfinite(j)
        for u,v,s1,s2 in((5,12,10000,100000),(5,22,10000,100000),(12,22,100000,100000)):o[f'pair{u}_{v}']=1.-np.isfinite(joint_den([s1,s2],[a[u],a[v]],600))
    if nm=='T17':m=moment_support(a[14],a[10],a[8]+2018);o['moment']=np.where(np.isfinite(m),np.log1p(m),9.)
    if nm=='T29':o['fraction']=(~rate_ok(a[1][:,None],np.arange(1,224),100000).any(1)).astype(float)
    for i,j,s in ORDER.get(nm,[]):o[f'ord{i}_{j}']=(a[i]>a[j]+s).astype(float)
    if nm=='T04':
        n,v=a[8]+2,a[9];ps=np.zeros(len(n),bool)
        for d in range(200):ps|=rate_ok(v,n+d,10000)&(d<=1.65*n+5)
        o['fraction']=(~ps).astype(float)
    if nm=='T06':o['range']=(a[5]*np.sqrt(2)>a[9]+1.5).astype(float)
    if nm=='T14':o['rounding']=(a[4]%50!=0).astype(float)
    if nm in('T06','T23','T36'):
        o['cntlik']=likelihood(T,ref) if 'cntlik' not in skip else np.zeros(len(X));cat,lev,cc,sc,scale=RU.GAPS[t.index];h,sd=a[cc].copy(),a[sc];g=X[f'f{cat:02d}'].to_numpy()==lev;ok=g&(h>0)
        if nm=='T06':ok&=h%100==0;h=h//100
        P=RU.gap_distributions()[t.index];h=h.clip(0,len(P)-1).astype(int);sel=ref[g[ref]];mg=np.bincount(h[sel],minlength=len(P))@P/len(sel);z=sd.clip(0,P.shape[1]-1).astype(int);sm=np.exp(-sd.clip(0)/scale/6)/(6*scale);L=np.log(P[h,z]+1e-3*sm);o['latmarg']=np.where(ok,np.clip(L-np.log(mg[z]+.03*sm),-6,6),0);o['latsmooth']=np.where(ok,np.clip(L-np.log(sm),-8,8),0);o['margsmooth']=np.where(g,np.clip(np.log(mg[z]+1e-3*sm)-np.log(sm),-8,8),0)
        if nm!='T06':k=h;o['range']=(((k==0)&(sd>.71*scale))|((k>0)&(sd>(51/np.sqrt(k.clip(1)))*scale))).astype(float)
    if t.index in RU.CLOCKS or t.index in(21,31,26,22):
        u=RU.units(T,ref)
        if t.index in RU.CLOCKS:
            for c,s in RU.CLOCKS[t.index].items():o[f'clock{c}']=RU.invalid_time(u[c],s,ref).astype(float)
        if t.index==21:o['mean']=RU.invalid_mean(u[12],u[3]+8,357872,501021.6).astype(float)
        if t.index==31:o['mean']=RU.invalid_mean(u[1],u[10]+7,38968,50102.16).astype(float)
        if t.index==26:o['moments4']=RU.invalid_moments(u[4],u[7],u[12]).astype(float)
        if t.index==22:y=X.f07.to_numpy()*1e6;e=np.abs(y-.25567*u[6]-481748.03);o['affine']=np.where(y>0,np.clip(np.log1p(e),0,8),-1.)
    if t.index in VARIANCE:
        U={}
        for c in t.num:
            g=estimate(X[c].to_numpy(float)[ref])
            if g.support>=.99:d,_=g.decode(X[c].to_numpy(float));U[c]=d-d[ref].min()
        o['varbound']=variance_bound(U,t.index).astype(float)
    cats=X[list(t.cat)].astype(str);R=cats.iloc[ref if cref is None else cref];nf=np.zeros(len(X));nb=np.zeros(len(X));up=np.zeros(len(X));npair=0
    for i,p in enumerate(cats):
        for j,q in enumerate(cats):
            if p==q or R[q].nunique()<2:continue
            g=R.groupby(p)[q]
            if (g.nunique()==1).all() and (R[p].value_counts()>=20).sum()>=2:k=R[p].value_counts();m=cats[p].map(g.first()[k[k>=10].index]);nb+=m.notna().to_numpy()&(m.to_numpy()!=cats[q].to_numpy());nf+=1
            if i<j:s=set(zip(R[p],R[q]));up+=~np.fromiter((z in s for z in zip(cats[p],cats[q])),bool,len(X));npair+=1
    if nf.max()>0:o['fd']=np.log1p(nb)
    if npair:o['unseenpairs']=np.log1p(up)
    return pd.DataFrame({k:np.nan_to_num(np.asarray(v,float),posinf=12,neginf=-12)[N:] for k,v in o.items() if k not in skip},index=x.index)
if __name__=='__main__':
    from scratch.donorlink.pools import frame
    from joblib import Parallel,delayed
    def one(n):
        t=read_table(n);s=split(t);cols=list(t.x.columns);ref=t.x.iloc[np.sort(s.ref)].reset_index(drop=True);S={0:t.x.iloc[np.setdiff1d(np.flatnonzero(t.y==0),s.ref)]}
        for g in range(1,10):f=frame(n,g,cols,ref,list(t.num));S[g]=f.sample(min(len(f),800),random_state=0)[cols]
        lab={g:t.x[t.y==g] for g in range(1,10) if (t.y==g).any()};L=pd.concat([lawfeats(t,s.ref,pd.concat(list(S.values())+list(lab.values())))]);i=0;out=[]
        for k,v in list(S.items())+[(f'lab{g}',v) for g,v in lab.items()]:out.append((k,L.iloc[i:i+len(v)].mean()));i+=len(v)
        return n,pd.DataFrame({k:v for k,v in out})
    for n,d in Parallel(n_jobs=8)(delayed(one)(n) for n in (sys.argv[1].split(',') if len(sys.argv)>1 else TABLES)):print('=====',n);print(d.round(2).to_string())
