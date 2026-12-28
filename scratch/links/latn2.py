"""Exact number of real test rows per table. A table's number columns were standardised on all its N real rows; a quarter of them (N/4) is the hidden sample the generators were fitted on, the others are the visible reals and the real test rows. The grid of every number column gives N k0 = integer (latn.py), and the spread gives (N-1)/d^2 + N k0^2 = integer with the parity of N k0 (only for coarse grids). Candidates N = those whose number of real test rows lies near the estimate of FUSION.
usage: latn2.py FUSION all|T,T [WIDTH .25: search range = estimate +- WIDTH x expected synthetic test rows + 15] -> scratch/links/ntrue.npz (for all)"""
import sys,numpy as np
from src.data import TABLES,read_table
from scratch.donorlink.cbase import index,y as Y
from scratch.links.latn import grid
def cols(T,nmax):
    t=read_table(T);y=np.asarray(t.y);R=t.x[y>=-1] ;R=t.x[y==0];G=[]
    for c in t.num:
        o=grid(R[c].to_numpy(float))
        if o and o[3]<.12 and o[2]*nmax<.3:
            u=np.unique(np.round(R[c].to_numpy(float),6));k=np.rint(u/o[0]+o[1]);sd=max(o[5],2.9e-7)/o[0]/max(np.sqrt(((k-k.mean())**2).sum()),1e-9);G.append((c,)+o+(sd,))   # sd = standard error of d / d
    return t,y,G
def like(N,G,spread=True):
    l=np.zeros(len(N));inf=[]
    for c,d,k0,se,mr,n,rs,sd in G:
        z=N*k0;f=abs(z-np.rint(z));s=np.sqrt((N*se)**2+.004**2);l+=-.5*np.minimum(f/s,5)**2-np.log(np.minimum(s*np.sqrt(2*np.pi),1));q=0
        if spread:
            for dd in(1,):   # the spread was computed with N - 1 (latn3.py)
                V=(N-1)/d**2;e=np.sqrt((2*V*sd)**2+(2*N*k0*se)**2+.01**2)
                if np.median(e)<.6:
                    w=V+N*k0**2;par=np.rint(z)%2;h=(w-par)/2;g=2*abs(h-np.rint(h));l+=-.5*np.minimum(g/e,5)**2-np.log(np.minimum(e*np.sqrt(2*np.pi)/2,1));q=1
        inf.append((c,round(float(np.median(s)),3),q))
    return l,inf
if __name__=='__main__':
    PO=np.load(sys.argv[1])['PO'];TT=TABLES if sys.argv[2]=='all' else sys.argv[2].split(',');WD=float(sys.argv[3]) if len(sys.argv)>3 else .25;O={}
    for T in TT:
        i=list(TABLES).index(T);ix=index[i];m=Y[ix]<0;e=PO[ix][m][:,0].sum();nt=int(m.sum());v=int((np.asarray(read_table(T).y)==0).sum());w=WD*(nt-e)+15;lo,hi=int((v+e-w)/.75),int(np.ceil((v+min(e+w,nt))/.75));N=np.arange(lo,hi+1);t,y,G=cols(T,hi)
        if not G:print(f'{T} no grid column; estimate {e:.0f} of {nt}');continue
        l,inf=like(N,G);p=l+(-.5*((N*.75-v-e)/(w/2))**2);p=np.exp(p-p.max());p/=p.sum();o=np.argsort(-p)[:4];O[T]=(N[o[0]],p[o[0]],l[o[0]]);print(f'{T} estimate {e:.0f} of {nt} test rows real | N {lo}..{hi} | '+' ; '.join(f'N {N[j]} p {p[j]:.3f} (ratio {l[j]:.1f}) real test rows {N[j]*.75-v:.1f}' for j in o)+f' | columns {[(c,s,q) for c,s,q in inf][:6]}')
    if sys.argv[2]=='all':np.savez('scratch/links/ntrue.npz',T=np.array(list(O)),N=np.array([v[0] for v in O.values()]),p=np.array([v[1] for v in O.values()]),l=np.array([v[2] for v in O.values()]))
