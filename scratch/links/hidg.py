"""Groups of fraction columns that share one hidden group size n (from the columns and pairs of hidn.py): a column joins a group (with the best offset n + o) when the log likelihood ratio of held-out training reals (2 folds) rises by more than .12 per row over the separate columns.
Step 2: with the best n per row, all other columns are tested against functions of n for every zero point (fftzero.test).
usage: hidg.py T,T|all -> scratch/links/hidg/<T>.pkl : dict(cols {c: (P, m)}, groups [((c, o), ..)], more [..])"""
import sys,pickle,numpy as np,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from joblib import Parallel,delayed
from src.data import TABLES
from scratch.links.hid2 import codes,ref,fit,like,NM
from scratch.links.fftzero import test
def work(T):
    f=Path(f'scratch/links/hidn/{T}.pkl')
    if not f.exists():return T,None
    H=pickle.load(open(f,'rb'));t,y,r,q=ref(T);R=t.x[r].reset_index(drop=True);R=R.sample(min(len(R),1500),random_state=0).reset_index(drop=True);C={c:(int(d['P']),int(d['m'])) for c,d in H['cols'].items()};n=len(R);rg=np.random.default_rng(0);fo=rg.integers(0,2,n);K={c:(codes(T,c,R[c])-C[c][1])%C[c][0] for c in C};mem={}
    def ll(g):
        g=tuple(sorted(g))
        if g in mem:return mem[g]
        Z=np.column_stack([K[c] for c,o in g]).astype(np.int64);P=np.array([C[c][0] for c,o in g],np.int64);O=np.array([o for c,o in g],np.int64);l=np.zeros(n)
        for k in(0,1):pr,p0=fit(Z[fo!=k],P,O,12);l[fo==k]=np.log(like(Z[fo==k],P,O,pr,p0,np.zeros(NM+1))[0])
        mem[g]=l.mean();return l.mean()
    G=[]
    for a,b,z,oa,ob,g_,h,s in H['pairs']:
        if z<8:continue
        ga=next((g for g in G if a in dict(g)),None);gb=next((g for g in G if b in dict(g)),None)
        if ga and gb:continue
        if ga is None and gb is None:
            best=max((ll(((a,0),(b,o))),o) for o in(-2,-1,0,1,2));gain=best[0]-ll(((a,0),))-ll(((b,0),))
            if gain>.12:G.append([(a,0),(b,best[1])])
        else:
            g=ga or gb;c=b if ga else a;o0=dict(g)[a if ga else b]+((ob-oa) if ga else (oa-ob));best=max((ll(tuple(g)+((c,o),)),o) for o in range(o0-2,o0+3));gain=best[0]-ll(tuple(g))-ll(((c,0),))
            if gain>.12:g.append((c,best[1]))
    out=[f'{T} single: '+' '.join(f'{c}(P{C[c][0]} m{C[c][1]}) {ll(((c,0),)):.2f}' for c in C)];more=[]
    for g in G:
        s=sum(ll(((c,0),)) for c,o in g);w=ll(tuple(g));out.append(f"   {T} group "+' '.join(f'{c}{o:+d}' for c,o in g)+f' joint {w:.2f} separate {s:.2f}')
        Z=np.column_stack([K[c] for c,o in g]).astype(np.int64);P=np.array([C[c][0] for c,o in g],np.int64);O=np.array([o for c,o in g],np.int64);pr,p0=fit(Z,P,O,12);L,E,B=like(Z,P,O,pr,p0,np.zeros(NM+1));nn=np.where(np.log(L)>2,B,0).astype(int);out.append(f'      rows with a clear n {np.mean(nn>0):.2f}, median {np.median(nn[nn>0]):.0f}')
        for c in t.num:
            if c in dict(g):continue
            k=codes(T,c,R[c])
            if k is None or np.ptp(k)<100:continue
            z=[x for x in test(k,nn,jmax=7) if x[0]>.08]
            for x in z[:2]:out.append(f'      {c}: {x[3]} P{x[4]} zero {x[5]} share {x[1]:.2f} shuffled {x[2]:.2f} rows {x[6]}');more.append((tuple(g),c)+x)
    D=Path('scratch/links/hidg');D.mkdir(exist_ok=True);pickle.dump(dict(cols=C,groups=[tuple(g) for g in G],more=more),open(D/f'{T}.pkl','wb'));return T,out
if __name__=='__main__':
    for T,o in Parallel(n_jobs=3)(delayed(work)(T) for T in (TABLES if sys.argv[1]=='all' else sys.argv[1].split(','))):
        if o:print('\n'.join(o),flush=True)
