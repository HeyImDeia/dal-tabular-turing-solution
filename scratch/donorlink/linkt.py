"""MEASUREMENT ONLY (record links are ruled out for the default file): what would comparisons with the visible real rows of the sister tables add? Family T36, T23, T06. Features per row: best and summed agreement with a sister row (exact values), number of complete agreements, noisy-copy and between-neighbours kernels, the two halves of G2. Trees on batches z230, z231 (default G8 rows), test on z201 and z203; attribution and detection AUC per generator with and without the features.
usage: linkt.py T36|T23|T06"""
import sys,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from src.data import TABLES,read_table
from scratch.donorlink.latt import grid
from scratch.donorlink.sis1 import AL,DIV,matchc7
from scratch.donorlink.g8ok import keep
from scratch.donorlink.slopeb import aucs
EN={'T36':('f03',dict(L734=0,L818=1,L946=2,L180=3,L876=4,L107=5)),'T23':('f01',dict(L858=0,L140=1,L397=2,L291=3,L826=4,L139=5,L356=6,L189=7,L467=8)),'T06':('f01',dict(L560=0,L444=1,L989=2,L612=3,L216=4,L701=5,L336=6,L731=7,L691=8))}
RL={T:read_table(T).x[np.asarray(read_table(T).y)==0] for T in AL}
def conv(T,X):
    m=AL[T];R=RL[T];d=pd.DataFrame(index=range(len(X)))
    for k in('n1','n2'):
        if k not in m:d[k]=np.nan;continue
        r=R[m[k]].to_numpy(float);g=grid(r);z=np.round((r-g[1])/g[0]).min();v=np.round((X[m[k]].to_numpy(float)-g[1])/g[0])-z;d[k]=v/DIV[T] if k=='n1' else v
    for k in('c7','c4','c2','c3','cr'):
        r=R[m[k]].astype(str).value_counts().index
        mp={l:(0 if i==0 else 1 if l=='L_RARE' else 2 if i==(2 if 'L_RARE' in r[:2] else 1) else 3) for i,l in enumerate(r)} if k=='cr' else {l:i for i,l in enumerate([q for q in r if q!='L_RARE']+(['L_RARE'] if 'L_RARE' in r else []))}
        d[k]=X[m[k]].astype(str).map(mp).fillna(3).astype(int).to_numpy()
    c,e=EN[T];d['e']=X[c].astype(str).map(e).fillna(9).astype(int).to_numpy();return d
C7={T:matchc7(conv('T36',RL['T36']),conv(T,RL[T]))[0] for T in('T23','T06')}
def cv(T,X):d=conv(T,X);d['c7']=d['c7'].map(C7[T]) if T in C7 else d['c7'];return d
CC=['c7','c4','c2','c3','cr','e']
def feats(T,X):
    x=cv(T,X);O=[]
    from scratch.donorlink.cuts import load
    t=read_table(T);cut=load(T)[:len(t.x.columns)]>0;Oc=list(t.num)+list(t.cat);sd={c:bool(cut[Oc.index(c)]) for c in t.x.columns};inv={k:c for k,c in AL[T].items()};inv['e']=EN[T][0]
    for S in AL:
        if S==T:continue
        z=cv(S,RL[S]);a,b=x.copy(),z.copy()
        if 'T36' in(S,T):a['e'],b['e']=a.e.where(a.e<6,9),b.e.where(b.e<6,9)
        P=[];n=len(a)
        num=[k for k in('n1','n2') if k in AL[S] and k in AL[T]];W={};K1={}
        for k in num:
            u=np.sort(z[k].to_numpy());v=a[k].to_numpy();w=b[k].to_numpy();tol=.55 if k=='n1' else .1;lo,hi=np.searchsorted(u,v-tol),np.searchsorted(u,v+tol);p=np.maximum((hi-lo)/len(u),.5/len(u));D=np.abs(v[:,None]-w[None]);W[k]=np.where(D<=tol,-np.log(p)[:,None],-7. if k=='n1' else -4.).astype('f4');r=lambda q:(np.searchsorted(u,q,'left')+np.searchsorted(u,q,'right'))/2/len(u);du=np.abs(r(v)[:,None]-r(w)[None]);K1[k]=np.log(np.where(D<=tol,np.minimum(10.,1/p[:,None]),np.where(du<=.055,9.,.02))).astype('f4')
        for k in CC:
            v,w=a[k].to_numpy(),b[k].to_numpy();p=(np.bincount(w,minlength=12)+.5)/len(w);eq=v[:,None]==w[None];W[k]=np.where(eq,-np.log(p[v])[:,None],-3.5).astype('f4');K1[k]=np.where(eq,np.log(.83/p[v]+.17)[:,None],np.log(.17)).astype('f4')
        lse=lambda A:(lambda m:(m+np.log(np.exp(A-m).sum(1,keepdims=True)))[:,0])(A.max(1,keepdims=True))
        A=sum(W.values());o=[lse(A),A.max(1),(np.sum([W[k]>0 for k in W],0)==len(W)).sum(1),np.sort(A,1)[:,-2]];o.append(lse(sum(K1.values())))
        for side in(True,False):
            ks=[k for k in W if sd[inv[k]]==side];o.append(lse(sum(W[k] for k in ks)) if ks else np.zeros(n))
        O+=o
    return np.column_stack(O).astype('f4')
if __name__=='__main__':
    import lightgbm as lgb,time
    from scratch.donorlink.rawrows import rows
    T=sys.argv[1];t0=time.time();DA={}
    for N in(230,231,201,203):
        R=rows(T,N);V,G,F,I=[],[],[],[]
        for r in range(4):
            a=np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True);g=a['g'];m=(g<99)&keep(f'z{N}8a',T,g,a['k']);V.append(a['V'][0][m].astype('f4'));G.append(g[m].astype(int));F.append(np.concatenate([feats(T,R[r][m].iloc[i:i+3000]) for i in range(0,m.sum(),3000)]))
        DA[N]=[np.concatenate(v) for v in(V,G,F)];print(N,len(DA[N][1]),f'{time.time()-t0:.0f}s',flush=True)
    c=np.load('scratch/donorlink/post10_k1.npz')['C'][list(TABLES).index(T)][-9:];c=c/c.sum();TR=[np.concatenate([DA[N][i] for N in(230,231)]) for i in range(3)];TE=[np.concatenate([DA[N][i] for N in(201,203)]) for i in range(3)];w=(1/np.bincount(TR[1],minlength=10))[TR[1]]
    f=TE[2];y=TE[1];print('complete agreements with a sister row: reals %.3f |'%((f[:,2]+f[:,9])[y==0]>0).mean(),' '.join(f'G{g} {((f[:,2]+f[:,9])[y==g]>0).mean():.3f}' for g in range(1,10)))
    for nm,use in(('base',0),('with sister rows',1)):
        X=np.hstack([TR[0],TR[2]]) if use else TR[0];Z=np.hstack([TE[0],TE[2]]) if use else TE[0];L=0
        for sd in(0,1):m=lgb.train(dict(objective='multiclass',num_class=10,learning_rate=.06,num_leaves=15,min_data_in_leaf=60,feature_fraction=.2,bagging_fraction=.6,bagging_freq=1,max_bin=63,lambda_l2=5,verbosity=-1,num_threads=4,seed=sd),lgb.Dataset(X,TR[1],weight=w/w.mean()),300);L=L+np.log(m.predict(Z)+1e-7)
        _,A,D=aucs(L,y,c);print(f'{T} {nm:16s} attribution {A.mean():.4f} detection {D.mean():.4f} |','A',np.round(A,3).tolist(),'D',np.round(D,3).tolist(),f'{time.time()-t0:.0f}s',flush=True)
