"""No row occurs twice in a competition table: a synthetic row that equals a real row of the table was dropped when the tables were made. The simulated rows do not know this. For every cached row of a batch (bits added): 1 = equals a known real row, 2 = equals a hold-out real (reals of the query part), 4 = equals a test row, 8 = equals a labelled synthetic row, 16 = equals an earlier simulated row of the same generator copy.
The hidden sample of the generators is NOT part of a competition table. So a simulated row that equals a row of the hidden sample of its OWN world (worlds.train_pos) is possible, only an equal row outside of it makes the simulated row impossible: 32 = equals a known, test or labelled row outside of the own hidden sample, 64 = equals a hold-out real outside of the own hidden sample. (T36, z235: four fifths of the rows with the marks 1 to 8 equal a row of their own hidden sample.)
usage: dmask.py T,T N,N [jobs] -> scratch/links/dm/z<N>_<T>.npy ; prints the shares by generator"""
import sys,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from pathlib import Path
from joblib import Parallel,delayed
from src.data import read_table
from src.split import split
def key(X):
    X=X.copy()
    for c in X.columns:
        if X[c].dtype.kind=='f':X[c]=np.round(X[c].astype(float),6)+0.
    return pd.util.hash_pandas_object(X.astype(str),index=False).to_numpy()
def job(T,N):
    from scratch.donorlink import rawrows
    f=Path(f'scratch/links/dm/z{N}_{T}.npy');f.parent.mkdir(exist_ok=True);t=read_table(T);y=np.asarray(t.y);s=split(t);k=key(t.x);assert len(np.unique(k))==len(k),(T,'rows are not distinct');q=np.zeros(len(y),bool);q[np.asarray(s.query)]=True;X=rawrows.rows(T,N,fold=True);m=[];g=[];ks=np.argsort(k)
    from scratch.donorlink.worlds import train_pos   # after rows(): its settings of the batch are needed
    for r in range(4):
        z=np.load(f'scratch/donorlink/xc/z{N}8a/{T}_{r}.npz',allow_pickle=True);gg=z['g'].astype(int);kk=key(X[r][0]);c=X[r][1];assert len(kk)==len(gg)==len(c);b=np.zeros(len(kk),np.uint8);sim=(gg>0)&(gg<10)
        for bit,w in((1,(y==0)&~q),(2,(y==0)&q),(4,y<0),(8,y>0)):b|=(np.isin(kk,k[w])*bit).astype(np.uint8)
        d=pd.DataFrame(dict(k=kk,g=gg,c=z['k'].astype(int))).duplicated().to_numpy();b|=(d*16).astype(np.uint8)
        j=ks[np.minimum(np.searchsorted(k[ks],kk),len(k)-1)];hit=k[j]==kk;own=np.zeros(len(kk),bool);assert np.isin(c[sim],(0,1)).all()
        for cc in(0,1):h=np.zeros(len(k),bool);h[train_pos(T,r,cc)]=True;own|=(c==cc)&h[j]
        out=hit&~own&sim;ho=(y[j]==0)&q[j];b|=((out&~ho)*32).astype(np.uint8);b|=((out&ho)*64).astype(np.uint8);m.append(b);g.append(gg)
    m,g=np.concatenate(m),np.concatenate(g);np.save(f,m);return T,N,'\n'.join('   '+n+' '.join(f'G{c} {((m[g==c]&bit)>0).mean():.4f}' for c in range(1,10) if (g==c).any()) for bit,n in((1,'known real  '),(2,'hold-out    '),(4,'test row    '),(8,'labelled    '),(16,'repeated    '),(15,'any         '),(32,'IMPOSSIBLE  '),(64,'same, hold-out')))
if __name__=='__main__':
    for T,N,s in Parallel(n_jobs=int(sys.argv[3]) if len(sys.argv)>3 else 4)(delayed(job)(T,N) for T in sys.argv[1].split(',') for N in map(int,sys.argv[2].split(','))):print(T,N);print(s,flush=True)
