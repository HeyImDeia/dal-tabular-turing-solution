"""pool.py with exact category maps. The level maps of lk.py are likelihood ratios learned on confident twins and still give about 10 to 15 % of the weight to chance partners, so about a quarter of the translated rows carried a wrong level. Here the twins are counted again in rounds in which all OTHER columns have to agree under the maps of the round before, chance partners are subtracted, and a level of the sister goes to its one partner level (or is drawn from the counts where the table merges rare levels differently).
maps(T, S) -> per column a matrix levels(T) x levels(S), columns sum to 1. Everything else as pool.py (own cache). usage: poolx.py T S (prints the maps)"""
import sys,os,numpy as np,pandas as pd
from src.data import TABLES,read_table
from scratch.links.lk import COL,DIV,CAT,info,code,lrs,tol
from scratch.links.pool import match,certain,draw
_x={}
def sharp(P):
    """a level of the sister has ONE partner level (twconf2.py: partners that cannot be chance agree in one cell per level); only merged rare levels of column cr are drawn"""
    j=np.arange(P.shape[1]);i=P.argmax(0);O=np.zeros_like(P);O[i,j]=1.;return np.where(P.max(0)>=.5,O,P)
def maps(T,S,rounds=6):
    if (T,S) in _x:return _x[T,S]
    a,b=info(T),info(S);L=lrs(T,S);ka,kb=a['w']>.9,b['w']>.9;A={k:v[ka] for k,v in a['X'].items()};B={k:v[kb] for k,v in b['X'].items()};N0=np.ones((ka.sum(),kb.sum()),bool)
    for n in('n1','n2'):
        if n in A and n in B:N0&=np.abs(A[n][:,None]-B[n][None])<=(tol(T,S) if n=='n1' else .1)
    ok={c:L[c]>1. for c in CAT};E={c:ok[c][A[c][:,None],B[c][None]] for c in CAT};out={}
    for rd in range(rounds):
        for c in CAT:
            N=N0.copy()
            for d in CAT:
                if d!=c:N&=E[d]
            I,J=np.nonzero(N);g=(np.bincount(I,minlength=N.shape[0])[I]==1)&(np.bincount(J,minlength=N.shape[1])[J]==1);I,J=I[g],J[g];n=np.zeros(L[c].shape);np.add.at(n,(A[c][I],B[c][J]),1);pa=(np.bincount(A[c],minlength=len(n))+.1);pa=pa/pa.sum();phi=max(1-n.max(0).sum()/max(n.sum(),1),.005);nj=n.sum(0);e=phi*nj*pa[:,None];x=n-e-1.5*np.sqrt(e);x[(n<2)&(n<.5*nj)]=0;x[x<.05*nj]=0;x=np.maximum(x,0);x[-1]=0
            P=x/np.maximum(x.sum(0),1e-9);o=(L[c]*pa[:,None])[:-1]**3;o=np.vstack([o/np.maximum(o.sum(0),1e-12),np.zeros(P.shape[1])]);P=np.where(x.sum(0)>0,P,o);P=sharp(P) if c!='cr' else P;out[c]=(P,n,phi);ok[c]=P>.02;E[c]=ok[c][A[c][:,None],B[c][None]]
    _x[T,S]={c:v[0] for c,v in out.items()};_x[T,S,'n']={c:v[1:] for c,v in out.items()};return _x[T,S]
def translate(T,S,seed=0):
    """rows of S (pool.certain) in the coordinates of T, exact maps"""
    a,b=info(T),info(S);M=maps(T,S);t,s=read_table(T),read_table(S);X=s.x[certain(S)].reset_index(drop=True);z=code(S,X);n=len(X);rg=np.random.default_rng([seed,t.index,s.index]);o={};cT,m=COL[T],''
    x1=z['n1']*DIV[S]/DIV[S];v=np.round(x1) if DIV[T]==1 else np.round(x1*DIV[T]+(rg.integers(-DIV[T]//2,DIV[T]//2+1,n) if DIV[S]<DIV[T] else 0));g=a['g']['n1'];o[cT['n1']]=(v+a['z']['n1'])*g[0]+g[1]
    if 'n2' in cT:
        g=a['g']['n2'];o[cT['n2']]=(z['n2']+a['z']['n2'])*g[0]+g[1] if 'n2' in z else np.full(n,np.nan)
        if 'n2' not in z:m=cT['n2']
    for c in CAT:
        lv=a['lv'][c] if c!='e' else a['ec'];k=len(lv);P=M[c][:k];P=P/np.maximum(P.sum(0),1e-12);u=rg.random(n);C=np.cumsum(P[:,z[c]],0);i=(u[None]>C).sum(0).clip(0,k-1);v=np.array(lv,object)[i]
        if c=='e':w=[q.split('|') for q in v];o[cT['e1']]=[q[0] for q in w];o[cT['e2']]=[q[1] for q in w]
        else:o[cT[c]]=v
    d=pd.DataFrame(o)
    for c in t.x.columns:
        if c not in d:d[c]=np.nan;m=c
    d=d[list(t.x.columns)];d['__src']=S;d['__miss']=m;return d,z
def pool(T):
    if ('pool',T) in _x:return _x['pool',T]
    t=read_table(T);y=np.asarray(t.y);own=t.x[y==0].reset_index(drop=True);num=list(t.num);Ss=[S for S in COL if S!=T];Ss=sorted(Ss,key=lambda S:('n2' in COL[S])!=('n2' in COL[T]));o=[];zs=[]
    for S in Ss:
        d,z=translate(T,S);k=np.ones(len(d),bool)
        for S0,z0 in zs:k&=~match(S,z,S0,z0).any(1)
        zs.append((S,{c:v[k] for c,v in z.items()}));o.append(d[k])
    D=pd.concat(o,ignore_index=True)
    for c in sorted(set(D['__miss'])-{''}):
        don=pd.concat([own,D[D['__miss']==''][list(own.columns)]],ignore_index=True);w=(D['__miss']==c).to_numpy();D.loc[w,c]=draw(D[w],c,don,num,7)
    for c in num:D[c]=D[c].astype(float).round(6)
    _x['pool',T]=D;_x['poolz',T]={S:z for S,z in zs};return D
def shared(T,X):
    """pool rows that have a full match among the rows X of T"""
    D=pool(T);a=code(T,X);w=np.zeros(len(D),bool)
    for S,z in _x['poolz',T].items():w[(D['__src']==S).to_numpy()]=match(T,a,S,z).any(0)
    return w
if __name__=='__main__':
    T,S=sys.argv[1:3];M=maps(T,S);a,b=info(T),info(S)
    for c in CAT:
        la=(a['lv'][c] if c!='e' else a['ec'])+['?'];lb=(b['lv'][c] if c!='e' else b['ec'])+['?'];n,phi=_x[T,S,'n'][c];kb=np.bincount(b['X'][c][b['w']>.9],minlength=len(lb));p=M[c];r=(kb*p.max(0)).sum()/kb.sum();print(f'{T}<-{S} {c} partners {int(n.sum())} chance share {phi:.3f} | rows with a certain level {r:.3f} |',' ; '.join(f'{lb[j]}>'+'/'.join(f'{la[i]}{p[i,j]:.2f}' for i in np.argsort(-p[:,j])[:4] if p[i,j]>.02)+f' ({int(n[:,j].sum())}/{kb[j]})' for j in range(len(lb)-1)))
    t=read_table(T);y=np.asarray(t.y);own=t.x[y==0].reset_index(drop=True);D=pool(T);z=_x['poolz',T][S];N=match(T,code(T,own),S,z);i,j=np.nonzero(N);g=(np.bincount(i,minlength=N.shape[0])[i]==1)&(np.bincount(j,minlength=N.shape[1])[j]==1);i,j=i[g],j[g];P=D[D['__src']==S].reset_index(drop=True).iloc[j].reset_index(drop=True);Q=own.iloc[i].reset_index(drop=True);e=pd.DataFrame({c:(np.abs(P[c].astype(float)-Q[c])<2e-6) if c in t.num else (P[c].astype(str)==Q[c].astype(str)) for c in own.columns});miss=set(D['__miss'][D['__src']==S]);print(T,'<-',S,len(i),'unique twins; equal values',e.mean().round(3).to_dict(),'| all columns the sister has equal %.3f'%e[[c for c in e if c not in miss]].all(axis=1).mean())
