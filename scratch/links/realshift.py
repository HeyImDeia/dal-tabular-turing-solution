"""Do training reals (cached rows of class 0) have the same inputs as unseen reals? Both groups are compared inside the same view (same context of the densities): training reals of the view against the hold-out reals and the test rows, the test rows weighted by their probability to be real (POST = final_*.npz, PO). For every input two z scores: KS distance and the most different single value (share >= 1 %). Large values = leak or shift, the models learn something about training reals that is not true for unseen reals.
usage: LKDIR=.. POST=.. realshift.py N T,T [smallest z printed] ; inputs x.. = tree cache (with name), L.. = extra inputs"""
import sys,os,numpy as np
from pathlib import Path
from src.data import read_table,TABLES
from src.split import split
from scratch.donorlink.cbase import index,y as Y
XC='scratch/donorlink/xc/';LK=Path(os.environ['LKDIR']);PO=np.load(os.environ['POST'])['PO'];N=sys.argv[1];ZM=float(sys.argv[3]) if len(sys.argv)>3 else 5
for T in sys.argv[2].split(','):
    t=read_table(T);s=split(t);y=np.asarray(t.y)[s.query];ix=index[list(TABLES).index(T)];assert (Y[ix]==y).all();p=PO[ix];p=p[:,0]/p.sum(1);w=np.where(y==0,1.,np.where(y<0,p,0.));E=np.load(LK/f'z{N}_{T}.npy');o=0;ZK=[];ZA=[];IN=[]
    for r in range(4):
        with np.load(f'{XC}z{N}8a/{T}_{r}.npz',allow_pickle=True) as a:g=a['g'].astype(int);V=a['V'][0].astype('f4');nm=[str(v) for v in a['names']]
        V=np.nan_to_num(np.hstack([V,E[o:o+len(g)].astype('f4')]),nan=-9.,posinf=99,neginf=-99);o+=len(g);nx=V.shape[1]-E.shape[1];nm=[f'x{j}' for j in range(nx-len(nm))]+nm+[f'L{j}' for j in range(E.shape[1])];C,W=V[g==0],V[g==99];q=w>.02;W,u=W[q],w[q];ne=u.sum()**2/(u**2).sum();n=len(C);zk=[];za=[];inf=[]
        for j in range(V.shape[1]):
            v=np.r_[C[:,j],W[:,j]];k=np.argsort(v,kind='stable');v=v[k];a=np.r_[np.full(n,1/n),np.zeros(len(u))][k].cumsum();b=np.r_[np.zeros(n),u/u.sum()][k].cumsum();e=np.r_[v[1:]!=v[:-1],True];D=(a-b)[e];zk.append(np.abs(D).max()*np.sqrt(n*ne/(n+ne)))
            A,B=np.diff(np.r_[0,a[e]]),np.diff(np.r_[0,b[e]]);m=(A*n+B*ne)/(n+ne);f=(m>=.01)
            if f.any():z=np.abs(A-B)[f]/np.sqrt(np.maximum(m[f]*(1-m[f]),1e-6)*(1/n+1/ne));i=z.argmax();za.append(z[i]);inf.append((v[e][f][i],A[f][i],B[f][i]))
            else:za.append(0.);inf.append((0,0,0))
        ZK.append(zk);ZA.append(za);IN.append(inf)
    ZK,ZA=np.array(ZK).mean(0),np.array(ZA).mean(0);out=[]
    for j in np.argsort(-np.maximum(ZK/1.0,ZA/2.6)):
        if ZA[j]>=ZM or ZK[j]>=ZM/2.2:out.append(f'{nm[j]} KS {ZK[j]:.1f} value {ZA[j]:.1f} ({IN[0][j][0]:.4g}: training {IN[0][j][1]:.3f} unseen {IN[0][j][2]:.3f})')
    print(T,f'inputs {len(nm)}, mean KS statistic {ZK.mean():.2f} (tree cache {ZK[:nx].mean():.2f}, extra {ZK[nx:].mean():.2f}), above: {len(out)} |',' ; '.join(out[:9]),flush=True)
