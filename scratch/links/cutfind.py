"""Finds the two blocks of generator G2 (two-block bootstrap: every block is drawn from the real rows on its own) again from the competition's own files and compares them with the stored constants cutA.npz / cutB.npz. Nothing of the stored cuts goes into the search: it starts from random cuts.
Rows: labelled G2 rows of the training file plus the test rows that a finished submission gives to G2 (synthetic > .5 and G2 the largest of the nine columns). Score of a cut: density of these rows if the two blocks are independent; a block has a tree density (columns in bins, pairs with the most mutual information among the real rows, one spanning tree per block). The larger block holds round(.6 x number of columns) columns.
usage: cutfind.py SUBMISSION.csv tables|all [jobs 6] [random starts 40]"""
import sys,time
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from src.data import TABLES,read_table
from src.split import split
def codes(t,ref,nb=12):
    """integer code per column; the bins come from the real reference rows"""
    out=[]
    for c in t.num+t.cat:
        x=t.x[c]
        if c in t.num:v=x.to_numpy(float);u=np.unique(v[ref]);e=np.unique(np.quantile(v[ref],np.linspace(0,1,nb+1)[1:-1])) if len(u)>nb else (u[1:]+u[:-1])/2;out.append(np.searchsorted(e,v,side='right'))
        else:s=x.astype(str).to_numpy();l,n=np.unique(s[ref],return_counts=True);l=l[np.argsort(-n,kind='stable')][:15];m={a:k for k,a in enumerate(l)};out.append(np.array([m.get(a,len(l)) for a in s]))
    return np.stack(out,1)
class Score:
    def __init__(s,t,rows,N0=10.):
        sp=split(t);ref=np.r_[sp.ref,sp.cal];K=codes(t,ref);R,Q=K[ref],K[rows];N,L=R.shape;s.L,s.n,s.MI,s.lr,s.memo=L,len(Q),np.zeros((L,L)),{},{}
        for p in range(L):
            for q in range(p+1,L):
                A,B=R[:,p],R[:,q];na,nb=max(A.max(),Q[:,p].max())+1,max(B.max(),Q[:,q].max())+1;pa=(np.bincount(A,minlength=na)+.5)/(N+.5*na);pb=(np.bincount(B,minlength=nb)+.5)/(N+.5*nb);J=np.zeros((na,nb));np.add.at(J,(A,B),1);pr=np.outer(pa,pb)
                # information of the pair, every real row judged without itself; log ratio joint / product for the rows in question
                s.MI[p,q]=s.MI[q,p]=max(np.log((J[A,B]-1+N0*pr[A,B])/(N-1+N0)/pr[A,B]).mean(),0);s.lr[p,q]=np.log((J+N0*pr)/(N+N0)/pr)[Q[:,p],Q[:,q]]
    def tree(s,ix):
        k=ix.tobytes()
        if k in s.memo:return s.memo[k]
        o=np.zeros(s.n);M=s.MI[np.ix_(ix,ix)];n=len(ix);inn=np.zeros(n,bool);inn[0]=True;b=M[0].copy();p=np.zeros(n,int)
        for _ in range(n-1):
            v=np.where(inn,-1,b);j=int(v.argmax())
            if v[j]>.004:o+=s.lr[tuple(sorted((int(ix[j]),int(ix[p[j]]))))]
            inn[j]=True;u=M[j]>b;b=np.where(u,M[j],b);p=np.where(u,j,p)
        if len(s.memo)>20000:s.memo.clear()
        s.memo[k]=o;return o
    def ll(s,z):return np.logaddexp(s.tree(np.flatnonzero(z))+s.tree(np.flatnonzero(~z)),-4.).sum()    # -4: rows that are not from G2 count little
    def climb(s,z):
        """swaps one column of each block as long as that helps"""
        v=s.ll(z)
        while True:
            best=(v+1e-6,None)
            for a in np.flatnonzero(z):
                for b in np.flatnonzero(~z):
                    q=z.copy();q[a],q[b]=False,True;u=s.ll(q)
                    if u>best[0]:best=(u,q)
            if best[1] is None:return v,z
            v,z=best
def same(a,b):return np.array_equal(a,b) or (2*a.sum()==len(a) and np.array_equal(a,~b))
def run(T,sub,starts):
    t0=time.time();t=read_table(T);O=t.num+t.cat;L=len(O);k=int(round(.6*L));y=np.asarray(t.y);d=sub.reindex(np.asarray(t.ids).astype(str));G=d[[f'G{g}' for g in range(1,10)]].to_numpy(float)
    te=(y<0)&(d['synthetic'].to_numpy(float)>.5)&(np.nan_to_num(G).argmax(1)==1);rows=np.flatnonzero(te|(y==2))
    if len(rows)<8:return T,L,k,int((y==2).sum()),int(te.sum()),None,0,0,'too few rows',0,0,0
    s=Score(t,rows);rg=np.random.default_rng([28,int(T[1:])]);R=[]
    for q in range(starts):z=np.zeros(L,bool);z[rg.permutation(L)[:k]]=True;R.append(s.climb(z))
    v,z=max(R,key=lambda r:r[0]);hit=sum(r[0]>v-1e-6 for r in R);C={n:np.load(f'scratch/donorlink/cut{n}.npz')[T][:L]>0 for n in 'AB'};w=max('AB',key=lambda n:s.ll(C[n]));eq=[n for n in 'AB' if same(z,C[n])]
    if not eq and v-s.ll(C[w])<.05:eq=['?']    # equally good: columns without dependence on the others can change places
    diff='' if eq else ' '.join(O[j] for j in np.flatnonzero(z!=C[w])) if (z!=C[w]).sum()*2<=L else ' '.join(O[j] for j in np.flatnonzero(z==C[w]))+' (blocks named the other way round)'
    return T,L,k,int((y==2).sum()),int(te.sum()),z,v,s.ll(C[w]),('the stored cut '+'/'.join(eq) if eq!=['?'] else 'as good as the stored cut, exchangeable: '+' '.join(O[j] for j in np.flatnonzero(z!=C[w]))) if eq else 'other: '+diff,hit,len(R),time.time()-t0
if __name__=='__main__':
    f,tb=sys.argv[1:3];nj=int(sys.argv[3]) if len(sys.argv)>3 else 6;st=int(sys.argv[4]) if len(sys.argv)>4 else 40;sub=pd.read_csv(f,dtype={'row_id':str}).set_index('row_id');TT=list(TABLES) if tb=='all' else tb.split(',');OK=[];NO=[];FEW=[];TIE=[]
    print('table | columns, larger block | rows: labelled, from the submission | log likelihood of the found cut, of the stored cut | result | random starts that end there')
    for r in Parallel(n_jobs=nj,return_as='generator_unordered')(delayed(run)(T,sub,st) for T in TT):
        T,L,k,a,b,z,v,v0,txt,h,n,s=r;(FEW if z is None else OK if txt.startswith('the') else TIE if txt.startswith('as') else NO).append(T);print(f'{T} | {L} {k} | {a} {b} | {v:.1f} {v0:.1f} | {txt} | {h}/{n} | {s:.0f}s',flush=True)
    print('found again:',len(OK),'tables | equally good:',len(TIE),*sorted(TIE),'| other cut:',len(NO),*sorted(NO),'| too few rows of G2:',len(FEW),*sorted(FEW))
