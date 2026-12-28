"""Whole-number rule of the linked tables. A record describes a group of n quantities: n1 is their sample standard deviation, n2 (T36, T23) their count, f09 (T06) their sum. For records of certain categories the quantities are whole numbers, so n1 can only take the values that n whole numbers allow (and in T06 only those that agree with the sum).
Exact probabilities by dynamic programming over (count, sum, sum of squares) for exchangeable groups: a mixture of geometric-like quantity distributions, weights fitted by EM on the visible reference reals. The chance that a record follows the rule given the rest of the row comes from LightGBM on the reference reals (eight parts x two seeds, a reference row only gets models that did not see it).
usage: [RUIN=folder read] [RUOUT=folder written] rul.py T N,N,.. -> RUOUT/z<N>_<T>.npy = columns of RUIN + the new ones ; rul.py check"""
import os,sys,time;import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from src.data import read_table
from src.split import split
from scratch.links import lk as K
SM=49;NM=24;MU=[1.05,1.4,2.,3.2,5.5,10.,20.];ST={'T36':.01,'T23':.001,'T06':.01};KA=['c7','c4','c2','c3','d3','cr','e'];NF=8;SD=2
_c={}
def dp():
    """C[j,n] = cumulative sums over Q of P(sum = S, sum of squares = Q | n quantities, class j), sum limited to SM"""
    if 'C' in _c:return _c['C']
    QM=SM*SM;C=np.zeros((len(MU),NM+1,SM+1,QM+2));x=np.arange(1,SM+1)
    for j,mu in enumerate(MU):
        r=1-1/mu;q=(1-r)*r**(x-1.);q/=q.sum();P=np.zeros((SM+1,QM+1));P[0,0]=1
        for n in range(1,NM+1):
            N=np.zeros_like(P)
            for a,p in zip(x,q):
                if p<1e-12:break
                N[a:,a*a:]+=p*P[:SM+1-a,:QM+1-a*a]
            P=N;s=P.sum();C[j,n,:,1:]=np.cumsum(P,1)/max(s,1e-300)
    _c['C']=C;return C
def window(v,n,S,st):
    """range of the sum of squares Q that gives the printed deviation v (code) for n quantities with sum S"""
    a,b=np.maximum(v-.5005,0)*st,(v+.5005)*st;f=n*(n-1.);return np.ceil((f*a*a+S*S)/n-1e-9).astype(int),np.floor((f*b*b+S*S)/n+1e-9).astype(int)
def pint(v,n,st,S=None):
    """P(deviation code v | n, class) (summed over all sums S), or jointly with the sum S; shape rows x classes"""
    C=dp();QM=C.shape[3]-2;o=np.zeros((len(v),len(MU)));ok=(n>=2)&(n<=NM);SS=range(SM+1) if S is None else [None]
    for s in SS:
        sv=np.full(len(v),s) if S is None else S;k=np.flatnonzero(ok&(sv>=n)&(sv<=SM))
        if not len(k):continue
        lo,hi=window(v[k],n[k],sv[k].astype(float),st);lo,hi=np.clip(lo,0,QM+1),np.clip(hi,-1,QM);o[k]+=np.maximum(C[:,n[k],sv[k],hi+1]-C[:,n[k],sv[k],np.minimum(lo,hi+1)],0).T
    return o
def smooth(v,ref):
    """smooth density per grid step at code v from the reference codes (window of 6 % of the value, at least 20 steps)"""
    s=np.sort(ref);w=np.maximum(20.,.06*v)+.5;c=np.searchsorted(s,v+w)-np.searchsorted(s,v-w);return (c+.5)/(len(s)+1)/np.minimum(2*w,v+w+.5)
def coded(T,X):
    A=K.code(T,X);v=np.round(A['n1'].astype(float)/100/ST[T]).astype(int).clip(0,None);d=dict(A=A,v=v)
    if T=='T06':
        if 'g9' not in _c:from scratch.donorlink.latt import grid;t=read_table(T);r=t.x['f09'][np.asarray(t.y)==0].to_numpy(float);g=grid(r);_c['g9']=(g,np.round((r-g[1])/g[0]).min())
        g,m=_c['g9'];s=np.round((X['f09'].to_numpy(float)-g[1])/g[0])-m;d['s']=s;d['si']=np.abs(s/100-np.round(s/100))<.001;d['S']=np.round(s/100).astype(int)
    else:d['n']=A['n2'].astype(int)
    return d
def key(X,num):return pd.util.hash_pandas_object(pd.DataFrame({c:(np.round(X[c].to_numpy(float),5)+0. if c in num else X[c].astype(str).to_numpy(object)) for c in X.columns}),index=False).to_numpy()
class Rule:
    def __init__(s,T):
        from lightgbm import LGBMClassifier
        t=read_table(T);s.T,s.num=T,list(t.num);K.info(T);s.lv={c:sorted(t.x[c].astype(str).unique()) for c in t.x.columns if c not in t.num};R=t.x.iloc[np.sort(np.asarray(split(t).ref))].reset_index(drop=True);d=coded(T,R);s.ref=d['v'];s.rc=d
        # class weights (and in T06 the distribution of the count) by EM on the reference reals
        ps=smooth(d['v'],s.ref)
        if T=='T06':
            s.pn=np.r_[0,0,np.ones(NM-1)/(NM-1)];s.pj=np.ones(len(MU))/len(MU);s.pS=np.array([((d['S']==q)&d['si']).sum()+.5 for q in range(SM+1)]);s.pS/=s.pS.sum();u=d['si']&(d['v']>0)&(d['S']>1)&(d['S']<=SM);G=np.stack([pint(d['v'][u],np.full(u.sum(),n),ST[T],d['S'][u]) for n in range(NM+1)],1);b=.35;W=np.ones((NM+1,len(MU)))/len(MU);PN=s.pn[:,None]*W;q0=ps[u]*s.pS[d['S'][u]]
            for _ in range(300):
                L=G*PN[None];tot=L.sum((1,2));r=b*q0/(b*q0+(1-b)*tot);b=r.mean().clip(.02,.98);Z=((1-r)[:,None,None]*L/np.maximum(tot,1e-300)[:,None,None]).sum(0)+.02;Z[:2]=0;PN=Z/Z.sum()
            s.PN,s.b0=PN,b
        else:
            u=(d['n']>=2)&(d['n']<=NM)&(d['v']>0);G=pint(d['v'][u],d['n'][u],ST[T]);b=.4;pj=np.ones(len(MU))/len(MU)
            for _ in range(300):L=G*pj;tot=L.sum(1);r=b*ps[u]/(b*ps[u]+(1-b)*tot);b=r.mean().clip(.02,.98);pj=((1-r)[:,None]*L/np.maximum(tot,1e-300)[:,None]).sum(0)+.05;pj/=pj.sum()
            s.PN,s.b0=pj,b
        l=s.llr(d);s.use=l['use'];h=l['llr']>np.log(2.) if T!='T06' else l['llr']>np.log(1.5);s.k=key(R,s.num);u=s.use;D=s.frame(R,d);s.m=[];s.fold=[];P=np.zeros(len(R));W=np.zeros(len(R));v=h.astype(int)
        for sd in range(SD):
            f=np.random.default_rng([sd,int(T[1:]),9]).permutation(len(R))%NF;s.fold.append(dict(zip(s.k,f)))
            for q in range(NF):
                a=(f!=q)&u;s.m.append((sd,q,LGBMClassifier(n_estimators=200,learning_rate=.04,num_leaves=8,min_child_samples=12,colsample_bytree=.6,subsample=.8,subsample_freq=1,reg_lambda=5,verbose=-1,n_jobs=2,random_state=sd,max_cat_to_onehot=30,min_data_per_group=3).fit(D[a],v[a])))
        p=s.p(R,d);e=u;ll=lambda p:-np.mean(np.log(np.where(v[e]==1,p,1-p)));s.log=f'{T}: rows where the rule can be checked {u.mean():.2f}, holds {v[u].mean():.2f}, continuous share {s.b0:.2f}, class weights {np.round(s.PN if T!="T06" else s.PN.sum(0),2).tolist()}, chance of the rule from the rest of the row: gain {ll(np.full(e.sum(),v[e].mean()))-ll(p[e]):.3f} nats, rows with p > .9 or < .1: {((p[e]>.9)|(p[e]<.1)).mean():.2f}, there right {((p[e]>.5)==v[e])[(p[e]>.9)|(p[e]<.1)].mean():.3f}'
    def frame(s,X,d):
        D=pd.DataFrame({c:(X[c].to_numpy(float) if c in s.num else pd.Categorical(X[c].astype(str),categories=s.lv[c])) for c in X.columns})
        if s.T=='T06':D['si']=d['si'].astype(int)
        return D
    def p(s,X,d,k=None):
        k=key(X,s.num) if k is None else k;D=s.frame(X,d);P=np.zeros(len(D));W=np.zeros(len(D));fo=[pd.Series(k).map(f).fillna(-1).to_numpy().astype(int) for f in s.fold]
        for sd,q,m in s.m:
            u=(fo[sd]<0)|(fo[sd]==q)
            if u.any():P[u]+=m.predict_proba(D[u])[:,1];W[u]+=1
        return (P/W).clip(.005,.995)
    def llr(s,d):
        """log of P(number | rule) / P(number | smooth density); use = the rule can be checked for this row"""
        T=s.T;v=d['v'];ps=smooth(v,s.ref);n=len(v)
        if T=='T06':
            u=(d['si'])&(d['S']>=2)&(d['S']<=SM)&(v>0);L=np.zeros((n,NM+1));k=np.flatnonzero(u)
            for q in range(2,NM+1):L[k,q]=pint(v[k],np.full(len(k),q),ST[T],d['S'][k])@s.PN[q]
            tot=L.sum(1);r=tot/ps/np.where(u,s.pS[np.clip(d['S'],0,SM)],1);nh=np.where(tot>0,L.argmax(1),0);return dict(use=u,llr=np.where(u,np.log(r+1e-3),0),n=nh,pn=np.where(tot>0,L.max(1)/np.maximum(tot,1e-300),0),ps=ps)
        u=(d['n']>=2)&(d['n']<=NM)&(v>0);r=np.zeros(n);k=np.flatnonzero(u);r[k]=pint(v[k],d['n'][k],ST[T])@s.PN/ps[k]
        # most likely count for the number alone, whatever n2 says
        B=np.zeros((n,9));k2=np.flatnonzero(v>0)
        for q in range(2,9):B[k2,q]=pint(v[k2],np.full(len(k2),q),ST[T])@s.PN/ps[k2]
        return dict(use=u,llr=np.where(u,np.log(r+1e-3),0),n=np.where(B.max(1)>1,B.argmax(1),0),pn=np.log(B.max(1)+1e-3),ps=ps)
    def feats(s,X):
        d=coded(s.T,X);l=s.llr(d);p=s.p(X,d);u=l['use'];mix=np.where(u,np.log(p*np.exp(np.clip(l['llr'],-7,30))+(1-p)),0);n2=d['n'] if 'n' in d else d['S'];o=[np.where(u,l['llr'],-9),p,mix,l['n'],l['pn'],np.where(l['n']>0,l['n']-n2,-99),np.log(l['ps'])]
        if s.T=='T06':o+=[d['si']*1.,np.where(d['si'],p-.5,.5-p)]
        return np.column_stack(o).astype('f4')
NAMES=['rule llr','chance of rule','mixed llr','count from number','its weight','count - n2 (sum)','smooth density','whole sum','sum fits']
if __name__=='__main__':
    au=lambda a,b:(lambda r:(r[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(pd.Series(np.r_[a,b]).rank().to_numpy());t0=time.time()
    if sys.argv[1]=='check':
        for T in K.COL:
            s=Rule(T);print(s.log,f'{time.time()-t0:.0f}s',flush=True);S=pd.read_parquet(f'scratch/links/raw/z242_{T}.parquet');g=S.pop('__g').to_numpy();S=S[[c for c in S.columns if c in read_table(T).x.columns]];rg=np.random.default_rng(0);k=np.sort(np.concatenate([rg.permutation(np.flatnonzero(g==q))[:3000] for q in range(10)]));F=s.feats(S.iloc[k].reset_index(drop=True));gk=g[k];t=read_table(T);y=np.asarray(t.y);q=np.zeros(len(y),bool);q[np.asarray(split(t).query)]=True;H=s.feats(t.x[q&(y==0)].reset_index(drop=True));Q=s.feats(t.x[q&(y<0)].reset_index(drop=True))
            for j,nm in enumerate(NAMES[:F.shape[1]]):print(f'   {nm:18s} hold-out reals above G1..G9',' '.join(f'{au(H[:,j],F[gk==c,j]):.3f}' for c in range(1,10)))
            print('   rule clearly broken (mixed < -2): hold-out reals %.3f, test rows %.3f, simulated'%((H[:,2]<-2).mean(),(Q[:,2]<-2).mean()),' '.join(f'G{c} {(F[gk==c,2]<-2).mean():.3f}' for c in range(10)));print('   rule clearly holds (mixed > 1.5): hold-out reals %.3f, test rows %.3f, simulated'%((H[:,2]>1.5).mean(),(Q[:,2]>1.5).mean()),' '.join(f'G{c} {(F[gk==c,2]>1.5).mean():.3f}' for c in range(10)),flush=True)
        sys.exit()
    from scratch.links.lk5 import rowsf
    T=sys.argv[1];I=Path(os.environ.get('RUIN','scratch/links/lk5'));D=Path(os.environ.get('RUOUT','scratch/links/lk8'));D.mkdir(exist_ok=True);NN=[n for n in map(int,sys.argv[2].split(',')) if not (D/f'z{n}_{T}.npy').exists()]
    if NN:s=Rule(T);print(s.log,f'{time.time()-t0:.0f}s',flush=True)
    for N in NN:
        f=D/f'z{N}_{T}.npy';X=rowsf(T,N)[0];G=np.concatenate([s.feats(x.reset_index(drop=True)) for x in X]);L=np.load(I/f.name);assert len(L)==len(G),(len(L),len(G));np.save(f.with_suffix('.tmp.npy'),np.hstack([L,G]).astype('f2'));f.with_suffix('.tmp.npy').replace(f);print(T,N,L.shape,'+',G.shape,f'{time.time()-t0:.0f}s',flush=True)
