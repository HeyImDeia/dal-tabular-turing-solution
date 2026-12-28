"""All exact lines per pair of number columns and their common point (the raw zeros a0, b0): a - a0 = rho (b - b0) with discrete rho.
usage: lines.py T,T|all [show] -> scratch/links/lines/<T>.pkl : list of dict(a,b,a0,b0,single,lines=[(slope,intercept,share,neighbours)],cover=share of rows with at least 3 mates, chance)"""
import sys,pickle,numpy as np,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from joblib import Parallel,delayed
from src.data import TABLES,read_table
from src.split import split
from scratch.links.slope import share,M,BW
from scratch.links.grid3 import load
G=load()
def snap(T,c,v):
    """value on the exact decimal grid and its rounding error"""
    g=G.get((T,c));v=np.asarray(v,float)
    if not g:return v,.6e-6
    k=np.round((v-g[1])/g[0]);x=k*g[0]+g[1];return np.where(np.abs(x-v)<np.maximum(2e-6,.02*g[0]),x,v),.505*g[0]
def mates(a,b,ta,tb,a0,b0,A,B,TA,TB,wide=20,bs=1500,own=True):
    """for every row (a,b): number of different reference points (A,B) on the same line through (a0,b0), and the number expected by chance (window `wide` times as large)"""
    a,b,A,B=a-a0,b-b0,A-a0,B-b0;ex=np.zeros(len(a));ch=np.zeros(len(a))
    for s in range(0,len(a),bs):
        x,z=a[s:s+bs,None],b[s:s+bs,None];d=np.abs(x*B-z*A);e=1.05*(ta*np.abs(B)+tb*np.abs(A)+TA*np.abs(z)+TB*np.abs(x));n=(d<=e);w=(d<=wide*e)
        if own:same=(np.abs(x-A)<=1.1*ta)&(np.abs(z-B)<=1.1*tb);n&=~same;w&=~same
        ex[s:s+bs]=n.sum(1);ch[s:s+bs]=w.sum(1)
    return ex,np.maximum(ch-ex,0)/(wide-1)
def work(T):
    t=read_table(T);y=np.asarray(t.y);X=t.x[y==0];C=[c for c in t.num if X[c].nunique()>40];SN={c:snap(T,c,X[c]) for c in C};V={c:SN[c][0] for c in C};n=len(X);rg=np.random.default_rng(0);i,j=rg.integers(0,n,M),rg.integers(0,n,M);sh=rg.permutation(n);O=[];tol={c:SN[c][1] for c in C};fr={}
    for c in C:
        u,k=np.unique(np.round(V[c],5),return_counts=True);fr[c]=np.abs(V[c]-u[k.argmax()])>1e-4 if k.max()>.02*n else np.ones(n,bool)
    E=np.arange(-9,9+BW,BW)
    for x in range(len(C)):
        for z in range(x+1,len(C)):
            a,b=V[C[x]],V[C[z]];fa,fb=fr[C[x]],fr[C[z]];ta,tb=tol[C[x]],tol[C[z]];da=a[i]-a[j]
            def hist(bb,f):
                db=bb[i]-bb[j];w=(np.abs(da)>250*ta)&(np.abs(db)>250*tb)&fa[i]&fa[j]&f[i]&f[j]
                if w.sum()<2000:w=(np.abs(da)>25*ta)&(np.abs(db)>25*tb)&fa[i]&fa[j]&f[i]&f[j]
                s=da[w]/db[w];l=np.log(np.abs(s));return np.histogram(l[s>0],E)[0],np.histogram(l[s<0],E)[0],w.sum()
            h=hist(b,fb);s=hist(b[sh],fb[sh])
            if h[2]<2000:continue
            L=[]
            for sg in(0,1):
                H,S=h[sg].astype(float),s[sg]*h[2]/max(s[2],1);loc=np.convolve(H,np.ones(61)/61,'same');e=np.maximum(np.maximum(loc,S),1.);q=(H-e)/np.sqrt(e)
                for k in np.argsort(-q)[:14]:
                    if q[k]<7 or H[k]<2.5*e[k]:continue
                    be0=np.exp(E[k]+BW/2)*(1 if sg==0 else -1);best=None
                    for f in np.linspace(-BW,BW,61):
                        r=share(a,b,be0*np.exp(f),ta,tb,fa,fb)
                        if best is None or r[0]-r[1]>best[0]:best=(r[0]-r[1],be0*np.exp(f),r[2],r[0],r[1])
                    if best[3]>.007 and best[3]>4*best[4]+.004 and not any(abs(np.log(abs(best[1]/l[0])))<2e-3 and best[1]*l[0]>0 and abs(best[2]-l[1])<30*(ta+abs(best[1])*tb) for l in L):L.append(tuple(best[1:]))
            if not L:continue
            L.sort(key=lambda l:-l[2]);d=dict(a=C[x],b=C[z],lines=L,ta=ta,tb=tb,a0=None,b0=None,single=True)
            # common point: intersections of the strongest lines, the one through which most of them pass
            K=[(p,q) for p in range(min(len(L),8)) for q in range(p+1,min(len(L),8)) if abs(L[p][0]-L[q][0])>.01*abs(L[p][0])];B=None;w=fa&fb
            for p,q in K:
                b0=(L[q][1]-L[p][1])/(L[p][0]-L[q][0]);a0=L[p][0]*b0+L[p][1]
                m=[k for k,l in enumerate(L) if abs(a0-l[0]*b0-l[1])<6*(ta+abs(l[0])*tb)];sc=sum(L[k][2]-L[k][3] for k in m)
                if len(m)>=2 and (B is None or sc>B[0]+1e-9):B=(sc,m,a0,b0)
            if B:
                A=np.array([[1,-L[k][0]] for k in B[1]]);c=np.array([L[k][1] for k in B[1]]);W=np.sqrt([L[k][2] for k in B[1]]);a0,b0=np.linalg.lstsq(A*W[:,None],c*W,rcond=None)[0];P=np.unique(np.round(np.c_[a[w],b[w]],6),axis=0);u=rg.permutation(w.sum())[:700]
                r1=mates(a[w][u],b[w][u],ta,tb,a0,b0,P[:,0],P[:,1],ta,tb);d.update(a0=a0,b0=b0,single=False,nl=len(B[1]),cover=float((r1[0]>=3).mean()),ratio=float(r1[0].sum()/max(r1[1].sum(),1e-9)),strong=float((r1[0]>3*r1[1]+3).mean()))
            O.append(d)
    O.sort(key=lambda d:-d['lines'][0][2]);D=Path('scratch/links/lines');D.mkdir(exist_ok=True);pickle.dump(O,open(D/f'{T}.pkl','wb'));o=[f'{T}: {len(O)} pairs']
    for d in O[:16]:o.append(f"{T} {d['a']}/{d['b']} "+(f"zero ({d['a0']:.4f},{d['b0']:.4f}) through {d['nl']}/{len(d['lines'])} lines, rows with >=3 mates {d['cover']:.2f}, mates/chance {d['ratio']:.1f}, clearly linked {d['strong']:.2f} | " if not d['single'] else 'no common point | ')+' '.join(f'{l[0]:.4f}:{l[2]:.3f}' for l in d['lines'][:9]))
    return o
if __name__=='__main__':
    TT=TABLES if sys.argv[1]=='all' else sys.argv[1].split(',')
    for o in Parallel(n_jobs=4)(delayed(work)(T) for T in TT):print('\n'.join(o),flush=True)
