"""SMOTE-variant sampler (no torch)."""
import os,numpy as np,pandas as pd
from sklearn.neighbors import NearestNeighbors
from src.generate import encode,decode,design
_H={}
def hs(t,f=1.,cap=.8):
    """size of the generators' hidden training sample: (visible reals + real test rows) / 3. First stage (batches below z230): 77 % of the test rows count as real in every table. Second stage (REPOFF >= 924) or env HSF: sizes from the composition of the first stage (mkhs.py); matters where the number of training steps jumps, e.g. T36 below 500 rows"""
    N=int((t.y==0).sum());q=os.environ.get('HSF') or ('scratch/donorlink/hs_k1.npz' if int(os.environ.get('REPOFF','0'))>=924 else '')
    if q:
        if q not in _H:
            with np.load(q) as z:_H[q]={k:float(z[k]) for k in z.files}
        return min(int(cap*N),int(f*_H[q][t.name]))
    return min(int(cap*N),int(f*.33*(N+.77*(t.y==-1).sum())))
def sm(v,H,t,n,r):
    p=dict(k='5',lam='row',met='std',cat='mode');p.update(dict(a.split('=') for a in v.split(';') if a));num,cat=list(t.num),list(t.cat);z,co=encode(H,num);k=int(p['k'])
    if p['met']=='std':X=design(z,num,cat)
    elif p['met']=='num':X=design(z,num,[])
    elif p['met']=='raw':X=np.hstack([H[num].to_numpy(float)]+[pd.get_dummies(H[c]).to_numpy(float) for c in cat])
    elif p['met']=='mm':a=z[num].to_numpy(float);X=np.hstack([(a-a.min(0))/np.where(np.ptp(a,0)>0,np.ptp(a,0),1)]+[pd.get_dummies(H[c]).to_numpy(float) for c in cat])
    elif p['met']=='rand':X=None
    elif p['met'][:5]=='rauto':
        lim=float(p['met'][5:] or 300);a=z[num].to_numpy(float);sd=np.where(a.std(0)>0,a.std(0),1);w=[]
        for i,c in enumerate(num):
            q=sd[i] if c in co else 1.
            while q>lim:q/=10
            w.append(q)
        X=(a-a.mean(0))/sd*np.array(w)
    elif p['met'][:4]=='cols':a=z[p['met'][4:].split('+')].to_numpy(float);X=(a-a.mean(0))/np.where(a.std(0)>0,a.std(0),1)
    elif p['met'][:4]=='raw_':
        W=dict(q.split(':') for q in p['met'][4:].split('+'));a=z[num].to_numpy(float);sd=np.where(a.std(0)>0,a.std(0),1);X=(a-a.mean(0))/sd*np.array([float(W.get(c,W.get('o','0'))) for c in num])
    elif p['met']=='code':X=np.hstack([z[num].to_numpy(float)]+[pd.get_dummies(H[c]).to_numpy(float) for c in cat])
    elif p['met'].startswith('cw'):X=np.hstack([design(z,num,[])]+[pd.get_dummies(H[c]).to_numpy(float)*float(p['met'][2:]) for c in cat])
    a=r.integers(len(z),size=n)
    if X is None:ix=r.integers(len(z),size=(n,k+1));ix[:,0]=a
    else:ix=NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X[a],return_distance=False)
    if 'tm' in p:
        tm=int(p['tm']);cd=r.integers(0,len(z),(n,tm));D2=((X[cd]-X[a][:,None])**2).sum(2);D2[cd==a[:,None]]=1e18;bt=cd[np.arange(n),D2.argmin(1)]
    b=ix[np.arange(n),r.integers(1,k+1,size=n)] if 'tm' not in p else bt;u=r.random(n);o={}
    if p['lam']=='half':u=u*.5
    if p['lam'][0]=='b' and p['lam']!='beta':u=r.beta(float(p['lam'][1:]),float(p['lam'][1:]),n)
    if p['lam'][0]=='u':u=u*float(p['lam'][1:])
    if p['lam'][:3]=='ext':e=float(p['lam'][3:] or .5);u=r.random(n)*(1+2*e)-e
    if p['lam'][:3]=='sym':u=(r.random(n)*2-1)*float(p['lam'][3:])
    if p['lam'][:3]=='gau':u=r.normal(0,float(p['lam'][3:]),n)
    NS=float(p.get('ns','0'));SDV={c:z[c].to_numpy(float).std() for c in num}
    for c in num:
        x=z[c].to_numpy(float);uu=r.random(n) if p['lam']=='col' else u;w=x[a]+uu*(x[b]-x[a])+(r.normal(0,NS*SDV[c],n) if NS else 0);o[c]=np.rint(w) if c in co else w
    for c in cat:
        q=H[c].to_numpy()
        o[c]={'mode':lambda:np.array([pd.Series(j).mode().iloc[0] for j in q[ix[:,1:]]],dtype=object),'anchor':lambda:q[a],'pick':lambda:np.where(r.random(n)<.5,q[a],q[b]),'near':lambda:np.where(u<.5,q[a],q[b])}[p['cat']]()
    return decode(pd.DataFrame(o),co,num)
