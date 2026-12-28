"""Sequential tree donors with more options than seq2 (no torch import).
cfg keys: k=cart|rf|et l=leaf(int, or fraction of rows) d=depth mf=1|s|t|sk o=fwd|rev|num|cat|card|cardd|rnd nt=trees enc=code|oh|none|shuf
don=tree (random tree, then a random member of its leaf) | pool (all leaf members of all trees pooled) | pmm<k> (k closest predicted values) | uni (leaf member drawn from distinct values)
boot=0|1 ; oob=1 leaf members from all rows rather than the bootstrap sample ; dep=<m> only the last m columns as predictors ; gibbs=<r> r extra sweeps conditional on all other columns ; f=<x> max_samples share"""
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from sklearn.tree import DecisionTreeClassifier as DC,DecisionTreeRegressor as DR,ExtraTreeClassifier as EC,ExtraTreeRegressor as ER
def order(ref,num,k,rng):
    c=list(ref.columns);cat=[x for x in c if x not in num];nm=[x for x in c if x in num]
    return dict(fwd=c,rev=c[::-1],rnd=list(rng.permutation(c)),num=nm+cat,cat=cat+nm,card=sorted(c,key=lambda x:ref[x].nunique()),cardd=sorted(c,key=lambda x:-ref[x].nunique()))[k]
def gen(ref,num,cfg,n=900,seed=0):
    if 'hc=' in cfg:
        hc=int([a for a in cfg.split(';') if a.startswith('hc=')][0][3:]);hi=[c for c in ref.columns if c not in num and ref[c].nunique()>hc];R2=ref.copy()
        for c in hi:R2[c]=pd.factorize(ref[c],sort=True)[0].astype(float)
        x=gen(R2,list(num)+hi,';'.join(a for a in cfg.split(';') if not a.startswith('hc=')),n,seed)
        for c in hi:u=np.array(sorted(ref[c].unique()),object);x[c]=u[x[c].to_numpy(int)]
        return x
    p=dict(k='cart',l='5',d='0',mf='1',o='fwd',nt='',cp='0',mln='0',enc='code',boot='',don='tree',oob='0',dep='0',gibbs='0',f='1',mss='2',cs='donor',st='boot');p.update(dict(a.split('=') for a in cfg.split(';')))
    kind=p['k'];nt=int(p['nt'] or (1 if kind=='cart' else 10));boot=(p['boot'] or ('1' if kind=='rf' else '0'))=='1';rng=np.random.default_rng(seed);N=len(ref);cols=order(ref,num,p['o'],rng);D=np.empty((n,len(cols)),int);lf=float(p['l']);leaf=int(lf) if lf>=1 else max(1,int(np.ceil(lf*N)));code=[];Y=[]
    for c in cols:
        if c in num:v=ref[c].to_numpy(float).astype(np.float32);Y.append(v);code.append(v[:,None])
        else:
            z=pd.factorize(ref[c],sort=True)[0]
            if p['enc']=='shuf':z=rng.permutation(z.max()+1)[z]
            Y.append(z);code.append({'code':z[:,None],'shuf':z[:,None],'oh':np.eye(z.max()+1)[z],'none':np.zeros((N,0))}[p['enc']].astype(np.float32))
    mfm={'1':None,'s':'sqrt','t':1/3,'sk':'sqrt','l':'log2','h':.5};d=len(cols);G=int(p['gibbs']);don=p['don'];cp=float(p['cp'])
    if p['st']=='boot':D[:,0]=rng.integers(0,N,n)
    if G:D[:]=rng.integers(0,N,(n,d)) if p['st']!='row' else rng.integers(0,N,n)[:,None]
    sched=[(j,list(range(max(0,j-int(p['dep'])) if int(p['dep']) else 0,j))) for j in range(1,d)] if p['st']!='row' else []
    for _ in range(G):sched+=[(j,[i for i in range(d) if i!=j]) for j in range(d)]
    for j,pr in sched:
        isn=cols[j] in num;XT=np.hstack([code[i] for i in pr]);XS=np.hstack([code[i][D[:,i]] for i in pr]);y=Y[j]
        if XT.shape[1]==0:D[:,j]=rng.integers(0,N,n);continue
        mfv=None if (p['mf']=='sk' and isn) else mfm[p['mf']];imp=cp*(y.var() if isn else 1-np.sum((np.bincount(y)/N)**2));W=[];pred_t=np.zeros(N);pred_s=np.zeros(n);pick=rng.integers(0,nt,n)
        if p['cs']=='proba' and not isn or don[:3]=='pmm' and not isn:
            K=y.max()+1;Q=np.zeros((n,K))
        for k in range(nt):
            M=((ER if isn else EC) if kind=='et' else (DR if isn else DC))(min_samples_leaf=leaf,min_samples_split=int(p['mss']),max_depth=int(p['d']) or None,max_features=mfv,max_leaf_nodes=int(p['mln']) or None,min_impurity_decrease=imp,random_state=int(rng.integers(1e9)))
            ix=rng.integers(0,N,max(2,int(N*float(p['f'])))) if boot else (np.arange(N) if float(p['f'])==1 else rng.permutation(N)[:int(N*float(p['f']))])
            if don=='tree' and (isn or p['cs']=='donor'):
                m=pick==k
                if not m.any():continue
                M.fit(XT[ix],y[ix]);ib=np.arange(N) if p['oob']=='1' else ix;lt=M.apply(XT[ib]);ls=M.apply(XS[m]);o=np.argsort(lt,kind='stable');st=lt[o];lo=np.searchsorted(st,ls,'left');hi=np.searchsorted(st,ls,'right');D[m,j]=ib[o[lo+(rng.random(m.sum())*(hi-lo)).astype(int)]];continue
            M.fit(XT[ix],y[ix])
            if don=='pool' and (isn or p['cs']=='donor'):
                ib=np.arange(N) if p['oob']=='1' else ix;lt=M.apply(XT[ib]);ls=M.apply(XS);o=np.argsort(lt,kind='stable');st=lt[o];lo=np.searchsorted(st,ls,'left');hi=np.searchsorted(st,ls,'right');W.append((ib[o],lo,hi))
            elif isn:pred_t+=M.predict(XT)/nt;pred_s+=M.predict(XS)/nt
            else:Q[:,M.classes_]+=M.predict_proba(XS)/nt
        if don=='tree' and (isn or p['cs']=='donor'):continue
        if W:
            sz=np.stack([h-l for _,l,h in W],1).astype(float);cs=sz.cumsum(1);u=rng.random(n)*cs[:,-1];k=(cs>u[:,None]).argmax(1);r=(u-(cs[np.arange(n),k]-sz[np.arange(n),k])).astype(int)
            for q,(o,l,h) in enumerate(W):m=k==q;D[m,j]=o[np.minimum(l[m]+r[m],h[m]-1)]
        elif isn:
            q=int(don[3:]);o=np.argsort(pred_t,kind='stable');s=pred_t[o]+np.arange(N)*1e-12;c=np.searchsorted(s,pred_s);lo=np.clip(c-q//2,0,N-q);D[:,j]=o[lo+rng.integers(0,q,n)]
        else:
            Q=Q/Q.sum(1,keepdims=True);v=np.minimum((Q.cumsum(1)>rng.random((n,1))).argmax(1),Q.shape[1]-1);first=pd.Series(np.arange(N)).groupby(y).first();D[:,j]=first.loc[v].to_numpy()
    return pd.DataFrame({c:ref[c].to_numpy()[D[:,j]] for j,c in enumerate(cols)})[list(ref.columns)]
