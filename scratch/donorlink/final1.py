"""Last step of the final pipeline: from the saved query predictions of the model parts to the submission. No older model enters (no S5A, no earlier fusion).
1 mean log probabilities of the parts (ten classes) L
2 composition C, presence Q, row posterior from post14.py
3 copy tilt: every table has its own trained copy of the generators 3, 6, 7, 8, 9; exponential tilt in the space of simulated copies (qt.py ratios), fitted on the unlabelled test rows weighted by their posterior
4 shared-record evidence: test rows of a table that share rare exact values were probably copied from the same hidden record (belief propagation, grpbp2.py)
5 attribution score of generator g = log-likelihood ratio against the mixture of the other present generators; detector = log of the mean likelihood ratio (synthetic / real) with equal weight per present generator
usage: final1.py NAME PARTS COMPOSITION TILTSETS|- POOLS [jobs] -> scratch/donorlink/final_<NAME>.npz (S, N, F, E, EN, PO); POOLS = batches whose simulated rows give the limit shares, "z150,z152,z154" (the one that holds the table is used)
env TP 1.15 (sharpening of L), TPF (none; its own sharpening for the attribution columns that do not come from GP: 3 6 7 8 9; the detector and the columns of GP keep TP), EA .6 (weight of the shared-record evidence in the attribution), EAD (its weight in the detector, default EA), E6 0 (weight of the evidence "value on the limit of the hidden sample" for generator 6), KW 3 (exponent of the weights that count columns less which repeat together), EV 0 (second round of the shared-record evidence: the partners' weights raised by EV x the evidence of the first round), TD 1 (weight of the tilt in the detector), MIX .1 (share of the equal mixture in the weights of the generators: how much a generator still counts that the composition does not hold; .02 with the counts of capc.py, which generators are present is nearly certain there), LABT 0 (1 = the labelled rows of the table count as certain rows of their generator when the copy tilt of step 3 is fitted), GP (none; e.g. 1,2,5:XB = the attribution columns of these generators come from the parts XB instead of PARTS, everything else stays: a net that is trained long remembers the visible rows behind the copies of generators 1, 2 and 5, for these a short training is better), GM 0 (1 = in the columns of the OTHER generators the likelihoods of the generators named in GP come from the parts XB too: one comparison in which every generator is judged by the parts that suit it; no effect without GP), DET=TAG,TAG (other parts for real against synthetic: total likelihood of the nine generators against the real rows from DET, its split among the generators from PARTS)"""
import sys,os
import numpy as np,pandas as pd
from pathlib import Path
from joblib import Parallel,delayed
from scipy.special import logsumexp
from src.data import TABLES
SM=(3,6,7,8,9);TY=np.array([0,1,1,0,1,0,2,3,3,0]);TP,EA,TD=(float(os.environ.get(k,v)) for k,v in(('TP',1.15),('EA',.6),('TD',1.)));EAD=float(os.environ.get('EAD',EA));E6,KW,EV=(float(os.environ.get(k,v)) for k,v in(('E6',0.),('KW',3.),('EV',0.)));MIX=float(os.environ.get('MIX',.1));TPF=float(os.environ.get('TPF') or 0);LABT=int(os.environ.get('LABT','0'));GP=os.environ.get('GP','');GM=int(os.environ.get('GM','0'));GC,GX=([int(v) for v in GP.split(':')[0].split(',')],GP.split(':')[1].split('+')) if GP else ([],[])
nz=lambda S:S-logsumexp(S,1,keepdims=True)
def parts(T,PT):return np.mean([np.log(np.load(Path('scratch/g6hunt/pred')/t/f'{T}.npz')['P'].astype(float)+1e-7).mean(0) for t in PT],0)
def joint(L,D):
    """real against synthetic from D, the split among the generators from L"""
    o=L-L[:,[0]];o[:,1:]=nz(L[:,1:])+logsumexp(D[:,1:]-D[:,[0]],1,keepdims=True);return o
def scale(L,te,c0):
    """row posterior of the likelihoods L whose mean over the test rows te equals the composition c0 (expected rows)"""
    t=np.maximum(c0,1e-3)/te.sum();c=np.log(t)
    for _ in range(500):
        S=L[te]+c;S-=logsumexp(S,1,keepdims=True);m=np.exp(S).mean(0);c+=.7*np.log(t/np.maximum(m,1e-12))
        if abs(m-t).max()<1e-7:break
    return np.exp(nz(L+c))
def tilt(T,PO,te,qts,sc=.35,it=2,hi=2.,lo=-3.,nmin=8,nb=2500):
    from scratch.donorlink.etilt import fit
    D={}
    for q in qts:
        for g in SM:
            f=Path(f'scratch/donorlink/qt/{q}/{T}_{g}.npz')
            if not f.exists():continue
            z=np.load(f);A,B=z['A'].astype(float),z['B'].astype(float);mu=A.mean(0) if A.shape[1] else 0;D[q,g]=((A-mu)[np.random.default_rng(0).permutation(len(A))[:nb]],B-mu)
    f=np.zeros((len(PO),9))
    for _ in range(it):
        R=PO.copy();R[:,1:]*=np.exp(f);R/=R.sum(1,keepdims=True);f=np.zeros_like(f)
        for g in SM:
            u=np.where(te,R[:,g],0.);H=[D[q,g] for q in qts if (q,g) in D and D[q,g][0].shape[1]>1]
            if u.sum()<nmin or not H:continue
            j=np.flatnonzero(u>1e-3)
            for A,B in H:th,lz=fit(sc*A,sc*B[j],u[j]);f[:,g-1]+=np.clip(sc*B@th-lz,lo,hi)/len(H)
    return f
def limits(T,num,ref,pools,w7,w8):
    """shares of G6 rows on their own copy's limits and of G7 / G8 rows on the limits of the reference reals"""
    from scratch.donorlink.grpbp import satur
    z=[p for p in pools if Path(f'scratch/donorlink/sim/{p}/g6/{T}.parquet').exists()][0];pl,ph=satur(T,num,G6V=f'{z}/g6');R=np.round(ref,6);lo,hi=R.min(0),R.max(0);o=[]
    for g in(7,8):X=np.round(pd.read_parquet(f'scratch/donorlink/sim/{z}/g{g}/{T}.parquet')[num].to_numpy(float),6);o.append(((X==lo).mean(0),(X==hi).mean(0)))
    s=max(w7+w8,1e-9);return pl,ph,(w7*o[0][0]+w8*o[1][0])/s,(w7*o[0][1]+w8*o[1][1])/s
def shared(T,PO,yy,nolab,pools,k=KW,nmax=8,ev=EV):
    from src.data import read_table
    from src.split import split
    from scratch.donorlink.smv import hs
    from scratch.donorlink.grpbp2 import bp,colweights
    t=read_table(T);s=split(t);num=list(t.num);X=np.round(t.x.iloc[s.query][num].to_numpy(float),6);V=np.round(t.x[np.asarray(t.y)==0][num].to_numpy(float),6);LP=np.log(np.maximum(PO,1e-12));l=yy>0;te=yy<0
    def lw(LP):
        LW=np.column_stack([np.logaddexp.reduce(LP[:,TY==c],1) for c in range(4)])
        if not nolab:LW[l]=-14.;LW[np.flatnonzero(l),TY[yy[l]]]=0.
        return LW
    pl,ph,ql,qh=limits(T,num,t.x.iloc[np.sort(s.ref)][num].to_numpy(float),pools,PO[te,7].sum(),PO[te,8].sum());cw=colweights(V,k);f=lambda LP:bp(X,V,te|(l if not nolab else False),lw(LP),hs(t),pl,ph,ql,qh,cw,nmax=nmax,vis_self=yy==0)[0];E=f(LP)
    if ev:LP[:,[1,2,4]]+=ev*np.clip(E[:,0],-5,5)[:,None];E=f(LP)
    return E
if __name__=='__main__':
    from scratch.donorlink.cbase import y,index
    NAME,PT,CO,QT,PL=sys.argv[1:6];nj=int(sys.argv[6]) if len(sys.argv)>6 else 3;PT=PT.split(',');DE=[v for v in os.environ.get('DET','').split(',') if v];QT=[] if QT=='-' else QT.split(',');assert all(any(Path('scratch/donorlink/qt',q).glob('*.npz')) for q in QT),('tilt sets without files',QT);PL=PL.split(',');out=Path(f'scratch/donorlink/final_{NAME}.npz');assert not out.exists(),out;Z=np.load(f'scratch/donorlink/post10_{CO}.npz');C,Q=Z['C'],Z['Q'];n=len(y);S,F=np.zeros((n,9)),np.zeros((n,9));N=np.zeros(n);PO=np.zeros((n,10));LL=np.zeros((n,10));L2=np.zeros((n,10))
    for i,T in enumerate(TABLES):
        ix=index[i];te=y[ix]<0;L=parts(T,PT);L=joint(L,parts(T,DE)) if DE else L;L=TP*(L-L[:,[0]]);p=scale(L,te,C[i])
        if QT:
            lb=(y[ix]>0)&(LABT>0);a=p.copy();a[lb]=np.eye(10)[y[ix][lb]];F[ix]=tilt(T,a,te|lb,QT);L=L.copy();L[:,1:]+=F[ix];p=scale(L,te,C[i])
        PO[ix]=p;LL[ix]=L
        if GC:v=parts(T,GX);v=joint(v,parts(T,DE)) if DE else v;v=TP*(v-v[:,[0]]);v[:,1:]+=F[ix];L2[ix]=v
    R=Parallel(n_jobs=nj)(delayed(shared)(T,PO[ix],y[ix],q,PL) for q in(False,True) for T,ix in zip(TABLES,index)) if EA>0 or EAD>0 else [np.zeros((len(ix),4)) for _ in range(2) for ix in index]
    E,EN=np.concatenate(R[:38]),np.concatenate(R[38:]);e,e6=(np.clip(np.where((y>0),EN[:,c],E[:,c]),-5,5) for c in(0,1))
    for i,T in enumerate(TABLES):
        ix=index[i];c=C[i,1:]+1e-6;w=np.log((1-MIX)*c/c.sum()+MIX/9)-np.log(1/9);O=LL[ix][:,1:].copy();
        if GC and GM:O[:,[g-1 for g in GC]]=L2[ix][:,GC]
        if TPF:O=TPF/TP*(O-F[ix])+F[ix]
        O[:,[0,1,3]]+=EA*e[ix][:,None];O[:,5]+=E6*e6[ix];G=nz(O)+w;S[ix]=np.stack([nz(O)[:,g]-logsumexp(np.delete(G,g,1),1) for g in range(9)],1)
        if GC:
            O=L2[ix][:,1:].copy();O[:,[0,1,3]]+=EA*e[ix][:,None];O[:,5]+=E6*e6[ix];G=nz(O)+w
            for g in GC:S[ix,g-1]=nz(O)[:,g-1]-logsumexp(np.delete(G,g-1,1),1)
        q=Q[i]/Q[i].sum();D=LL[ix][:,1:]-(1-TD)*F[ix];D=D.copy();D[:,[0,1,3]]+=EAD*e[ix][:,None];D[:,5]+=E6*e6[ix];N[ix]=logsumexp(D+np.log((1-MIX)*q+MIX/9),1)
    assert np.isfinite(S).all() and np.isfinite(N).all();np.savez(out,S=S,N=N,F=F,E=E,EN=EN,PO=PO,L=LL);__import__('scratch.donorlink.savem',fromlist=['x']).settings('final_'+NAME,parts=PT,detector_parts=DE,columns=GP,composition=CO,tilt=QT,pools=PL);print('saved',out,'S range',S.min().round(1),S.max().round(1),'N range',N.min().round(1),N.max().round(1),'expected synthetic share',round(float(PO[y<0][:,1:].sum()/(y<0).sum()),4))
