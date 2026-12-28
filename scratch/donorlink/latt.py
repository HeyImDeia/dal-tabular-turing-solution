"""Number grids of the standardised numeric columns: smallest step s and offset so that all visible reals lie on the grid (tolerance of the six printed decimals). For every column with a grid: share of on-grid values among hold-out reals (grid from the other half), labelled rows of every generator, test rows and simulated rows.
usage: latt.py [SIMDIR]"""
import sys;import numpy as np,pandas as pd
from src.data import TABLES,read_table
def grid(v,tol=2.2e-6):
    u=np.unique(np.round(v,6))
    if len(u)<4:return None
    d=np.diff(u);d=d[d>3e-6]
    best=None
    # candidate steps: smallest gaps and their fractions; keep the largest step that explains all gaps
    for c in np.unique(np.round(np.sort(d)[:12],6)):
        for q in (1,2,3,4,5,6):
            s=c/q
            if s<2e-5:continue
            # refine the step by least squares over increasing ranges
            s0=s
            for lim in (20,100,500,1e4,1e9):
                m=(u-u[0])<=lim*s0
                k=np.round((u[m]-u[0])/s0)
                if k.max()<1:continue
                s0=(k*(u[m]-u[0])).sum()/(k*k).sum()
            k=np.round((u-u[0])/s0);off=np.abs(u-u[0]-k*s0-np.median(u-u[0]-k*s0))
            if off.max()<tol and (best is None or s0>best[0]):best=(s0,u[0]+np.median(u-u[0]-k*s0))
    return best
def on(v,g,tol=2.6e-6):
    k=np.round((v-g[1])/g[0]);return np.abs(v-g[1]-k*g[0])<tol
if __name__=='__main__':
    H=sys.argv[1] if len(sys.argv)>1 else None;tot={}
    for T in TABLES:
        t=read_table(T);y=np.asarray(t.y);num=list(t.num);o=[]
        S=pd.read_parquet(f'scratch/donorlink/sim/{H}/{T}_0.parquet') if H and __import__('os').path.exists(f'scratch/donorlink/sim/{H}/{T}_0.parquet') else None
        for c in num:
            x=t.x[c].to_numpy(float);R=x[y==0];g=grid(R)
            if g is None:continue
            dens=min(1,5.2e-6/g[0])
            if dens>.5:continue
            m={'step':g[0],'range/step':(R.max()-R.min())/g[0],'uniq':len(np.unique(R)),'chance':dens,'test':on(x[y<0],g).mean()}
            for q in range(1,10):
                if (y==q).any():m[f'G{q}']=on(x[y==q],g).mean()
                if S is not None and (S['__g']==q).any():m[f's{q}']=on(S.loc[S['__g']==q,c].to_numpy(float),g).mean()
            o.append((c,m))
        print(T,'numeric',len(num),'with grid',len(o),flush=True)
        for c,m in o:print('   ',c,' '.join(f'{k} {v:.3g}' if k in('step','range/step','uniq','chance') else f'{k} {v:.2f}' for k,v in m.items()))
