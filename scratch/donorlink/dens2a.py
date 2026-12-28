"""dens2.py with the enlarged reference of augctx.py: the ARF / CART-chain / forest-chain densities are fitted on samples of the size of the generators' training sample (or all context rows when fewer) drawn from half A + one fold of confidently real test rows. Same 11 columns and layout; rows that are not scored are 0.
usage: dens2a.py OUT reps tables|all [K]"""
import sys,time;from scratch.donorlink.dens import *
def one2(a):
    n,rep,OUT,K=a;f=OUTD/OUT/f'{n}_{rep}.npz'
    if f.exists():return n,rep,0.
    t0=time.time();from scratch.donorlink.augctx import prep
    from scratch.donorlink.smv import hs
    p=prep(n,rep);t,cols,M,nA0,sz,isc,ok,fold=(p[k] for k in('t','cols','M','nA','sz','isc','ok','fold'));h_=hs(t);iscat=np.array([c in t.cat for c in cols]);o=np.arange(len(cols));O=list(t.num)+list(t.cat);cut=__import__('scratch.donorlink.cuts',fromlist=['load']).load(n)[:len(cols)]>0;A1=np.array([i for i in o if cut[O.index(cols[i])]]);B1=np.array([i for i in o if not cut[O.index(cols[i])]]);rng=np.random.default_rng([rep,t.index,8]);out=np.zeros((len(M),11),'f')
    for c_ in(0,1):
        q=np.flatnonzero(ok&(fold==c_));C=np.r_[np.arange(nA0),p['E'][p['Ef']==c_]];X=M[C];Q=M[q];nA=len(C);scale=np.where(X.std(0)>0,X.std(0),1.);V=np.vstack([X,Q]);U=np.zeros_like(V)
        for j in o:r=np.sort(X[:,j]);U[:,j]=ndtri(np.clip(((np.searchsorted(r,V[:,j],'left')+np.searchsorted(r,V[:,j],'right'))/2+.5)/(nA+1),.3/nA,1-.3/nA))
        UA,UQ=U[:nA],U[nA:];F0=np.sum([seq_logpdf(X,isc,UA,UQ,Q,'cart',10**6,[j],rng) for j in o],0);m0=min(int(.85*nA),h_);c=min(1.,m0/h_);l4,l1=max(3,round(30*c)),max(3,round(20*c));R=[[],[],[]];sub=lambda:np.sort(rng.choice(nA,m0,replace=False))
        for k in range(K):
            od=[o,o[::-1],rng.permutation(o)][k%3];b=sub();m,_=arf_fit(X[b],rng=rng);R[0].append(arf_logpdf(m,X[b],iscat,Q,scale));b=sub();R[1].append(seq_logpdf(X[b],isc,UA[b],UQ,Q,'cart',l4,list(od),rng));R[2].append(seq_logpdf(X[b],isc,UA[b],UQ,Q,'rf',l1,list(od),rng))
        R=np.maximum(np.array(R),-1e3);pm=[]
        if len(A1) and len(B1) and os.environ.get('PMI'):
            for k in range(4):u,v=(A1,B1) if k%2==0 else (B1,A1);u,v=rng.permutation(u),rng.permutation(v);b=sub();z=lambda w:seq_logpdf(X[b],isc,UA[b],UQ,Q,'rf',l1,list(w),rng);pm.append(z(np.r_[u,v])-z(u)-z(v))
        out[q]=np.column_stack([F0,R.mean(1).T,(logsumexp(R,1)-np.log(K)).T,R.std(1).T,np.mean(pm,0) if pm else np.zeros(len(Q))])
    E=out[nA0:] if os.environ.get('PMI') else out[nA0:,:4];z=sz[1:]-nA0;f.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,q=E[:z[1]],B=E[z[1]:z[2]],h=E[z[2]:z[3]],g3=E[z[3]:z[4]],g6=E[z[4]:z[5]],g7=E[z[5]:z[6]],g8=E[z[6]:z[7]],g9=E[z[7]:z[8]]);return n,rep,time.time()-t0
if __name__=='__main__':
    from src.data import TABLES,read_table
    OUT,reps,tb=sys.argv[1:4];K=int(sys.argv[4]) if len(sys.argv)>4 else 9;TT=list(TABLES) if tb=='all' else tb.split(',');J=[(n,r,OUT,K) for r in [int(v) for v in reps.split(',')] for n in sorted(TT,key=lambda n:-read_table(n).x.size)]
    with ProcessPoolExecutor(int(os.environ.get('W','12'))) as ex:
        for n,r,s in ex.map(one2,J,chunksize=1):print(n,r,f'{s:.0f}s',flush=True)
