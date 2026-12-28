"""Hidden group behind a record of the linked tables T36, T23, T06, learned from the visible real rows of the competition tables. A record describes n quantities that are not negative: n1 = their sample standard deviation, n2 (T36, T23) = how many of them are at least 1, f09 (T06) = their sum. Three kinds of records, depending on the categories:
 A  n2 positive whole numbers and an unknown number of zeros
 B  the same and one fraction below 1 with two decimals (in T06 the fraction can be read off the sum)
 C  no rule (smooth density of n1 given n2 or given the sum; the deviation cannot be larger than sum / root 2)
Exact probabilities by dynamic programming over (positives, sum, sum of squares) for a mixture of geometric-like quantities; weights and the distribution of the zeros by EM on the visible reference reals. The chance of A, B, C given the row comes from LightGBM (soft labels, eight parts x two seeds, a reference row only gets models that did not see it).
usage: [RUIN=folder read] [RUOUT=folder written] rul3.py T N,N,.. -> RUOUT/z<N>_<T>.npy = columns of RUIN + 18 new ones ; rul3.py check [T,T]"""
import os,sys,time;import numpy as np,pandas as pd,numba as nb,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from src.data import read_table
from src.split import split
from scratch.links import lk as K
from scratch.links.rul import coded,key,smooth,ST
SM=49;NM=24;KB=8;MU=[1.05,1.4,2.,3.2,5.5,10.,20.];NF=8;SD=2;ZB=np.array([(0,0),(1,1),(2,2),(3,3),(4,4),(5,6),(7,9)]);KG=np.r_[0,1,2,3,np.full(NM-3,4)];NC=18;KAP=30.
_c={}
def pmf():
    """C[j,k,S,Q] = P(sum S, sum of squares Q | k positive whole numbers, class j), sum limited to SM"""
    if 'C' in _c:return _c['C']
    QM=SM*SM;C=np.zeros((len(MU),NM+1,SM+1,QM+1),'f4');x=np.arange(1,SM+1)
    for j,mu in enumerate(MU):
        r=1-1/mu;q=(1-r)*r**(x-1.);q/=q.sum();P=np.zeros((SM+1,QM+1));P[0,0]=1;C[j,0]=P
        for n in range(1,NM+1):
            N=np.zeros_like(P)
            for a,p in zip(x,q):
                if p<1e-12:break
                N[a:,a*a:]+=p*P[:SM+1-a,:QM+1-a*a]
            P=N;C[j,n]=P/max(P.sum(),1e-300)
    _c['C']=C;return C
@nb.njit(parallel=True,cache=True)
def tabA(C,ZB,st,vm):
    """kind A without the sum: probability of the deviation code v for k positives, class j, bin of zeros b: out[b,j,k,v]"""
    J,KM,S1,Q1=C.shape;o=np.zeros((len(ZB),J,KM,vm+1),np.float32)
    for k in nb.prange(KM):
        for b in range(len(ZB)):
            ok=0
            for z in range(ZB[b,0],ZB[b,1]+1):ok+=(k+z>=2)
            if ok==0:continue
            for z in range(ZB[b,0],ZB[b,1]+1):
                n=k+z
                if n<2:continue
                for S in range(k,S1):
                    for Q in range(S,min(Q1,S*S+1)):
                        if C[J-1,k,S,Q]<=0 and C[0,k,S,Q]<=0:continue
                        w=(Q-S*S/n)/(n-1)
                        if w<-1e-9:continue
                        v=int(np.sqrt(max(w,0.))/st+.5)
                        if v<=vm:
                            for j in range(J):o[b,j,k,v]+=C[j,k,S,Q]/ok
    return o
@nb.njit(parallel=True,cache=True)
def tabB(D,ZB,st,vm,pf):
    """kind B without the sum: D[k,S,Q] pmf for one set of class weights, pf[f] distribution of the fraction in hundredths: out[k,b,v]"""
    KM,S1,Q1=D.shape;o=np.zeros((KM,len(ZB),vm+1))
    for k in nb.prange(KM):
        for b in range(len(ZB)):
            ok=0
            for z in range(ZB[b,0],ZB[b,1]+1):ok+=(k+1+z>=2)
            if ok==0:continue
            for z in range(ZB[b,0],ZB[b,1]+1):
                n=k+1+z
                if n<2:continue
                for S in range(k,S1):
                    for Q in range(S,min(Q1,S*S+1)):
                        p=D[k,S,Q]
                        if p<1e-9:continue
                        for f in range(1,100):
                            x=f/100.;w=(Q+x*x-(S+x)**2/n)/(n-1)
                            if w<0:w=0.
                            v=int(np.sqrt(w)/st+.5)
                            if v<=vm:o[k,b,v]+=p*pf[f]/ok
    return o
@nb.njit(parallel=True,cache=True)
def rows6(C,ZB,st,S_,f_,v_):
    """T06, likelihood of the deviation code v of single rows together with the whole part S of the sum, fraction f in hundredths (0: kind A, above: kind B): out[row,b,j,k]"""
    J,KM,S1,Q1=C.shape;o=np.zeros((len(S_),len(ZB),J,KM))
    for i in nb.prange(len(S_)):
        S=S_[i];x=f_[i]/100.;m=1 if f_[i]>0 else 0;a=max(v_[i]-.5,0.)*st;c=(v_[i]+.5)*st
        if S>=S1:continue
        for k in range(min(S+1,KM)):
            if (k==0)!=(S==0):continue
            for b in range(len(ZB)):
                w=ZB[b,1]-ZB[b,0]+1
                for z in range(ZB[b,0],ZB[b,1]+1):
                    n=k+m+z
                    if n<2:continue
                    h=(S+x)**2/n-x*x;lo=int(np.ceil((n-1)*a*a+h-1e-7));hi=int(np.floor((n-1)*c*c+h+1e-7))
                    for Q in range(max(lo,S),min(hi,Q1-1)+1):
                        for j in range(J):o[i,b,j,k]+=C[j,k,S,Q]/w
    return o
@nb.njit(parallel=True,cache=True)
def score6(C,ZB,st,S_,f_,v_,W,PZ,KG):
    """T06: P(v, k | S, f) for weights W[k,j] and zeros PZ[kind,kg,b]: out[row,k]"""
    J,KM,S1,Q1=C.shape;o=np.zeros((len(S_),KM))
    for i in nb.prange(len(S_)):
        S=S_[i];x=f_[i]/100.;m=1 if f_[i]>0 else 0;a=max(v_[i]-.5,0.)*st;c=(v_[i]+.5)*st
        if S>=S1:continue
        for k in range(min(S+1,KM)):
            if (k==0)!=(S==0):continue
            for b in range(len(ZB)):
                w=ZB[b,1]-ZB[b,0]+1;u=PZ[m,KG[k],b]/w
                for z in range(ZB[b,0],ZB[b,1]+1):
                    n=k+m+z
                    if n<2:continue
                    h=(S+x)**2/n-x*x;lo=int(np.ceil((n-1)*a*a+h-1e-7));hi=int(np.floor((n-1)*c*c+h+1e-7))
                    for Q in range(max(lo,S),min(hi,Q1-1)+1):
                        for j in range(J):o[i,k]+=C[j,k,S,Q]*W[k,j]*u
    return o
def dens(v,ref):
    """density per step of the deviation code: zero is a value of its own, the rest smooth"""
    z=(ref==0).sum();r=ref[ref>0];p=smooth(v,r)*(len(r)+1)/(len(ref)+1);return np.where(v==0,(z+.5)/(len(ref)+1),p)
def cond(v,a,rv,ra,ha,hv=.3,bs=4000):
    """smooth density of the deviation code v given a (log scale, width ha), without zero"""
    u=rv>0;rl,ra=np.log(rv[u]),ra[u];o=np.zeros(len(v));l=np.log(np.maximum(v,.5))
    for s in range(0,len(v),bs):
        e=slice(s,s+bs);w=np.exp(-.5*((a[e][:,None]-ra[None])/ha)**2)+1e-4;o[e]=(w*np.exp(-.5*((l[e][:,None]-rl[None])/hv)**2)).sum(1)/w.sum(1)/hv/2.5066
    return np.where(v>0,o/np.maximum(v,1),2e-4)
def ratio(v,s,rv,rs,hs=.5,hr=.035,bs=4000):
    """T06: smooth density of the deviation code given the sum (both in hundredths): v / s lies between 0 and 1 / root 2"""
    u=(rv>0)&(rs>0);rr=np.minimum(rv[u]/rs[u],.7071);rl=np.log(rs[u]);o=np.zeros(len(v));sm=np.maximum(s,.5);r=v/sm;l=np.log(sm)
    for a in range(0,len(v),bs):
        e=slice(a,a+bs);w=np.exp(-.5*((l[e][:,None]-rl[None])/hs)**2)+1e-4;k=sum(np.exp(-.5*((r[e][:,None]-q)/hr)**2) for q in(rr[None],-rr[None],1.4142-rr[None]));o[e]=(w*k).sum(1)/w.sum(1)/hr/2.5066
    lim=np.maximum(v-.5,0)<=(s+.5)*.70711;return np.where(lim,np.where(v>0,o/sm,2e-4),1e-7)
class Rule:
    def __init__(s,T,light=False):
        t=read_table(T);s.T,s.num=T,list(t.num);K.info(T);s.lv={c:sorted(t.x[c].astype(str).unique()) for c in t.x.columns if c not in t.num};R=t.x.iloc[np.sort(np.asarray(split(t).ref))].reset_index(drop=True);d=s.code(R);s.ref=d['v'];s.rd=d;s.vm=int(SM/2**.5/ST[T])+3;C=pmf();ps=dens(d['v'],s.ref);e=d['A']['e'];s.ne=int(max(K.info(T)['X']['e'].max(),e.max()))+2;J,B=len(MU),len(ZB);G4=KG.max()+1
        if T=='T06':s.fit6(d,ps,C)
        else:
            s6=six();s.pf=s6.pf;TA=tabA(C,ZB,ST[T],s.vm);DB=np.einsum('jkSQ,kj->kSQ',C[:,:KB+1],s6.W[:KB+1]/s6.W[:KB+1].sum(1,keepdims=True),optimize=True);TB=tabB(DB,ZB,ST[T],s.vm,s.pf)
            k=np.clip(d['n'],0,NM);u=(d['n']<=NM)&(d['v']<=s.vm);G=TA[:,:,k[u],d['v'][u]].transpose(2,0,1).astype(float);kb=np.clip(k[u],0,KB);H=TB[kb,:,d['v'][u]]*(k[u]<=KB)[:,None];kg=KG[k[u]];eu=e[u];W=np.zeros((G4,B,J))+1/B/J;WE=np.repeat(W[None],s.ne,0);ZF=s6.PZ[1].copy();P=np.tile([.55,.15,.3],(G4,1));pc=s.smoothC(d)[u]
            for it in range(200):
                L=G*WE[eu,kg];a=L.sum((1,2));LB=H*ZF[kg];b=LB.sum(1);r=P[kg]*np.column_stack([a,b,pc]);r/=np.maximum(r.sum(1,keepdims=True),1e-300);Z=r[:,0][:,None,None]*L/np.maximum(a,1e-300)[:,None,None]
                P=np.stack([(r[kg==g].sum(0)+[2,1,1])/((kg==g).sum()+4) for g in range(G4)]);W=np.stack([Z[kg==g].sum(0) for g in range(G4)])+.01;W/=W.sum((1,2),keepdims=True);WE=np.zeros_like(WE);np.add.at(WE,(eu,kg),Z);WE+=KAP*W[None];WE/=WE.sum((2,3),keepdims=True)
            s.tab=np.einsum('ezbj,bjzv->ezv',WE[:,KG].astype('f4'),TA,optimize=True);s.gl=np.einsum('zbj,bjzv->zv',W[KG].astype('f4'),TA,optimize=True);s.tb=np.stack([ZF[KG[q]]@TB[q] for q in range(KB+1)]).astype('f4');nk=np.bincount(k[u],weights=r[:,0],minlength=NM+1)+.05;s.pk=nk/nk.sum();s.pv=s.pk@s.gl;s.info=f'kinds A B C by count 0,1,2,3,4+ {np.round(P,2).tolist()} zeros {np.round(W.sum(2),2).tolist()}'
        if light:return
        s.k=key(R,s.num);l=s.llr(d);s.train(R,d,l)
        if T=='T06':s.trainf(R,d)
    def code(s,X):
        d=coded(s.T,X);d['v']=d['v'].astype(np.int64)
        if s.T=='T06':c=np.maximum(np.round(d['s']).astype(np.int64),0);d['c']=c;d['S']=c//100;d['f']=c%100
        return d
    def fit6(s,d,ps,C):
        J,B,G4=len(MU),len(ZB),KG.max()+1;S,f,v=d['S'],d['f'],d['v'];u=S<=SM;S,f,v=S[u],f[u],v[u];pc=s.smoothC(d)[u];G=rows6(C,ZB,ST['T06'],S,f,v);m=(f>0).astype(int);W=np.ones((NM+1,J));W/=W.sum();PZ=np.ones((2,G4,B))/B;b=np.array([.3,.6]);CS=C.sum(3)
        for _ in range(200):
            pS=np.einsum('kj,jkS->S',W,CS);L=G*W.T[None,None]*PZ[m][:,KG].transpose(0,2,1)[:,:,None,:]/pS[S][:,None,None,None];tot=L.sum((1,2,3));r=b[m]*pc/(b[m]*pc+(1-b[m])*tot);b=np.array([r[m==q].mean() for q in(0,1)]).clip(.02,.98);Z=(1-r)[:,None,None,None]*L/np.maximum(tot,1e-300)[:,None,None,None]
            W=Z.sum((0,1)).T+.02;W/=W.sum();PZ=np.stack([np.stack([Z[m==q].sum((0,2)).T[KG==g].sum(0) for g in range(G4)]) for q in(0,1)])+.05;PZ/=PZ.sum(2,keepdims=True)
        s.W,s.PZ,s.b=W,PZ,b;s.pS=np.einsum('kj,jkS->S',W,CS);h=np.bincount(f[(f>0)],weights=(1-r)[f>0],minlength=100);s.pf=(h+.5)/(h[1:].sum()+49.5);s.pf[0]=0
        # marginal of the deviation under the rule, for the fit measure
        s.pv=None;s.info=f'share without rule: whole sums {b[0]:.2f}, others {b[1]:.2f}, zeros (B) {np.round(PZ[1],2).tolist()}'
    def smoothC(s,d):
        r=s.rd
        return ratio(d['v'],d['s'],r['v'],r['s']) if s.T=='T06' else cond(d['v'],np.log(d['n']+.7),r['v'],np.log(r['n']+.7),.3)
    def llr(s,d):
        v=d['v'];ps=dens(v,s.ref);vv=np.clip(v,0,s.vm);inn=v<=s.vm;c=s.smoothC(d)/ps
        if s.T=='T06':
            u=d['S']<=SM;S=np.where(u,d['S'],0);q=pd.DataFrame(dict(S=S,f=d['f'],v=v)).drop_duplicates();O=score6(pmf(),ZB,ST['T06'],q.S.to_numpy(),q.f.to_numpy(),q.v.to_numpy(),s.W,s.PZ,KG);ix=pd.Series(np.arange(len(q)),index=pd.MultiIndex.from_frame(q)).loc[list(zip(S,d['f'],v))].to_numpy();tot=O.sum(1)[ix]/s.pS[S]*u;A=d['f']==0
            return dict(a=np.where(A,tot/ps,0),b=np.where(A,0,tot/ps),c=c,ps=ps,n=np.where(tot>0,O.argmax(1)[ix],-1),pn=np.where(tot>0,(O.max(1)/np.maximum(O.sum(1),1e-300))[ix],0),pmi=np.zeros(len(v)),any=np.zeros(len(v)),O=O,ix=ix)
        k=np.clip(d['n'],0,NM);u=(d['n']<=NM)&(d['n']>=0)&inn;e=np.clip(d['A']['e'],0,s.ne-1);a=np.where(u,s.tab[e,k,vv],0);b=np.where(u&(k<=KB),s.tb[np.clip(k,0,KB),vv],0);pv=np.where(inn,s.pv[vv],0);gl=np.where(u,s.gl[k,vv],0);B=s.pk[:,None]*s.gl[:,vv]*inn;b=np.where(u&(k>KB),s.smoothC(d),b)
        return dict(a=a/ps,b=b/ps,c=c,ps=ps,n=np.where(B.sum(0)>1e-9,B.argmax(0),-1),pn=B.max(0)/np.maximum(B.sum(0),1e-12),pmi=np.log((gl+1e-3*pv+1e-9)/(pv+1e-9)),any=np.log(pv/ps+1e-2))
    def train(s,R,d,l):
        from lightgbm import LGBMClassifier
        D=s.frame(R,d);n=len(R);p=np.tile([.55,.2,.25],(n,1));f_=[np.random.default_rng([sd,int(s.T[1:]),9]).permutation(n)%NF for sd in range(SD)];s.fold=[dict(zip(s.k,f)) for f in f_];Q=np.column_stack([l['a'],l['b'],l['c']])+1e-6
        for it in range(4):
            r=p*Q;r/=r.sum(1,keepdims=True);s.m=[]
            for sd in range(SD):
                for q in range(NF):
                    a=np.flatnonzero(f_[sd]!=q);X=pd.concat([D.iloc[a]]*3,ignore_index=True);y=np.repeat([0,1,2],len(a));w=r[a].T.ravel()+1e-4;s.m.append((sd,q,LGBMClassifier(objective='multiclass',n_estimators=120,learning_rate=.05,num_leaves=8,min_child_samples=12,min_sum_hessian_in_leaf=2.,colsample_bytree=.6,subsample=.8,subsample_freq=1,reg_lambda=5,verbose=-1,n_jobs=2,random_state=sd,max_cat_to_onehot=30,min_data_per_group=3).fit(X,y,sample_weight=w)))
            p=s.p(R,d,s.m,s.frame(R,d))
        mix=np.log((p*Q).sum(1));s.log=f'{s.T}: kinds A B C {np.round(r.mean(0),2).tolist()}, mean log gain over the smooth density {mix.mean():.3f} nats (smooth alone given the other number {np.log(l["c"]).mean():.3f}) | {s.info}'
    def trainf(s,R,d):
        """T06: kind of fraction of the sum (0 whole, 1 .32, 2 other) given the rest"""
        from lightgbm import LGBMClassifier
        y=s.kind(d);D=s.frame2(R,d);s.mf=[]
        for sd in range(SD):
            f=np.array([s.fold[sd][q] for q in s.k])
            for q in range(NF):a=f!=q;s.mf.append((sd,q,LGBMClassifier(objective='multiclass',n_estimators=120,learning_rate=.05,num_leaves=8,min_child_samples=10,colsample_bytree=.7,subsample=.8,subsample_freq=1,reg_lambda=5,verbose=-1,n_jobs=2,random_state=sd,max_cat_to_onehot=30,min_data_per_group=3).fit(D[a],y[a])))
    def kind(s,d):return np.where(d['f']==0,0,np.where(d['f']==32,1,2))
    def frame(s,X,d):
        D=pd.DataFrame({c:(X[c].to_numpy(float) if c in s.num else pd.Categorical(X[c].astype(str),categories=s.lv[c])) for c in X.columns})
        if s.T=='T06':D['si']=(d['f']==0).astype(int)
        return D
    def frame2(s,X,d):D=s.frame(X,d);D['si']=d['S'];return D.drop(columns=['f09'])
    def p(s,X,d,ms,D,k=None):
        k=key(X,s.num) if k is None else k;W=np.zeros(len(D));P=np.zeros((len(D),3));fo=[pd.Series(k).map(f).fillna(-1).to_numpy().astype(int) for f in s.fold]
        for sd,q,m in ms:
            u=(fo[sd]<0)|(fo[sd]==q)
            if u.any():P[u]+=m.predict_proba(D[u]);W[u]+=1
        P=(P/W[:,None]).clip(.003,1);return P/P.sum(1,keepdims=True)
    def feats(s,X):
        d=s.code(X);l=s.llr(d);k=key(X,s.num);p=s.p(X,d,s.m,s.frame(X,d),k);T6=s.T=='T06';lg=lambda x:np.log(x+1e-4);R=p[:,0]*l['a']+p[:,1]*l['b'];mix=lg(R+p[:,2]*l['c']);n2=d['S'] if T6 else d['n'];g=np.where(l['n']>=0,l['n']-n2,-99)
        if T6:
            y=s.kind(d);F=s.p(X,d,s.mf,s.frame2(X,d),k);ch=np.array([.01,.01,.98]);A=d['f']==0;pr=np.where(A,p[:,0],p[:,1])/np.where(A,p[:,0]+p[:,2],p[:,1]+p[:,2]);x=np.where(A,l['a'],l['b']);mix=lg(pr*x+(1-pr)*l['c']);o=[lg(x),pr,mix,lg(l['c']),lg(x/np.maximum(l['c'],1e-3)),np.log(pr*x/np.maximum((1-pr)*l['c'],1e-6)+1e-4),l['n'],l['pn'],g,np.log(l['ps']),A*1.,np.log(F[np.arange(len(y)),y]/ch[y]),F[:,1],F[:,0],(y==1)*1.,np.log(np.maximum(d['v'],.5)/np.maximum(d['c'],.5)*1.4142).clip(-6,3),((d['v']-.5)>(d['c']+.5)*.70711)*1.,np.log(F[np.arange(len(y)),y]/ch[y])+mix]
        else:o=[lg(l['a']),p[:,0],mix,lg(l['c']),lg(R/np.maximum(l['c'],1e-3)),np.log(R/np.maximum(p[:,2]*l['c'],1e-6)+1e-4),l['n'],l['pn'],g,np.log(l['ps']),lg(l['b']),p[:,1],l['pmi'],np.log(p[:,0]*np.exp(np.clip(l['pmi'],-7,30))+1-p[:,0]),l['any'],(d['v']==0)*1.,np.log(p[:,0]*l['a']+p[:,2]*l['c']+1e-4),np.zeros(len(X))]
        o=np.column_stack(o).astype('f4');assert o.shape[1]==NC;return o
_s={}
def six():
    if 's' not in _s:_s['s']=Rule('T06',light=True)
    return _s['s']
NAMES={'T06':['rule llr','chance of rule','mixed','smooth given sum','rule/smooth','posterior','count','its weight','count - sum','smooth','whole','kind of fraction','chance .32','chance whole','is .32','limit','above limit','mixed + kind'],'x':['A llr','chance A','mixed','smooth given count','rule/smooth','posterior','count','its weight','count - n2','smooth','B llr','chance B','fit','mixed fit','any count','zero','mixed A C','-']}
if __name__=='__main__':
    au=lambda a,b:(lambda r:(r[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(pd.Series(np.r_[a,b]).rank().to_numpy());t0=time.time()
    if sys.argv[1]=='check':
        for T in (sys.argv[2].split(',') if len(sys.argv)>2 else K.COL):
            s=Rule(T);print(s.log,f'{time.time()-t0:.0f}s',flush=True);S=pd.read_parquet(f'scratch/links/raw/z242_{T}.parquet');g=S.pop('__g').to_numpy();S=S[[c for c in S.columns if c in read_table(T).x.columns]];rg=np.random.default_rng(0);k=np.sort(np.concatenate([rg.permutation(np.flatnonzero(g==q))[:3000] for q in range(10)]));F=s.feats(S.iloc[k].reset_index(drop=True));gk=g[k];t=read_table(T);y=np.asarray(t.y);q=np.zeros(len(y),bool);q[np.asarray(split(t).query)]=True;H=s.feats(t.x[q&(y==0)].reset_index(drop=True));Q=s.feats(t.x[q&(y<0)].reset_index(drop=True))
            for j,nm in enumerate(NAMES['T06' if T=='T06' else 'x']):print(f'   {nm:18s} hold-out reals above G1..G9',' '.join(f'{au(H[:,j],F[gk==c,j]):.3f}' for c in range(1,10)),'| mean hold-out %.2f simulated reals %.2f'%(H[:,j].mean(),F[gk==0,j].mean()))
            for lo,hi in((-99,-2),(1.5,99)):print(f'   mixed between {lo} and {hi}: hold-out reals %.3f, test rows %.3f, simulated'%tuple(((x[:,2]>lo)&(x[:,2]<hi)).mean() for x in(H,Q)),' '.join(f'G{c} {((F[gk==c,2]>lo)&(F[gk==c,2]<hi)).mean():.3f}' for c in range(10)),flush=True)
        sys.exit()
    from scratch.links.lk5 import rowsf
    T=sys.argv[1];I=Path(os.environ.get('RUIN','scratch/links/lk5'));D=Path(os.environ.get('RUOUT','scratch/links/lk8'));D.mkdir(exist_ok=True);NN=[n for n in map(int,sys.argv[2].split(',')) if not (D/f'z{n}_{T}.npy').exists()]
    if NN:s=Rule(T);print(s.log,f'{time.time()-t0:.0f}s',flush=True)
    for N in NN:
        f=D/f'z{N}_{T}.npy';X=rowsf(T,N)[0];G=np.concatenate([s.feats(x.reset_index(drop=True)) for x in X]);L=np.load(I/f.name);assert len(L)==len(G),(len(L),len(G));np.save(f.with_suffix('.tmp.npy'),np.hstack([L,G]).astype('f2'));f.with_suffix('.tmp.npy').replace(f);print(T,N,L.shape,'+',G.shape,f'{time.time()-t0:.0f}s',flush=True)
