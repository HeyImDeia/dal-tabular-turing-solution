"""Virtual original levels behind L_RARE. The visible levels' rank-frequency curve is continued as a power law below the merge limit (about 1%); every rare row gets one of these levels at random.
sizes(v) -> shares of the virtual levels (sum = rare share); apply(v,s,r) -> column with '~k' levels in place of L_RARE; merge(v) -> back to L_RARE."""
import os,numpy as np,pandas as pd
# tail exponents of the level sizes behind L_RARE, keyed by column and number of visible reals (T15 f19, T32 f19, T15 f01): G9 rows (levels with fewer than 5-7 rows are redrawn), G3 and G8 rows of these columns hold far fewer rare levels than copies made with the default tail (rare2.py)
TAIL={('f19',1957):1.4,('f19',1952):1.4,('f01',1957):1.0}
def sizes(v,amin=.25,amax=1.6,small=.0015):
    nm=getattr(v,'name',None);v=pd.Series(v).astype(str);n=len(v);c=v.value_counts();R=c.get('L_RARE',0)/n
    if R<=0:return np.zeros(0)
    f=np.sort((c.drop('L_RARE',errors='ignore')/n).to_numpy())[::-1];V=len(f);a=TAIL.get((nm,n)) if int(os.environ.get('REPOFF','0'))>=924 else None
    if a:
        # second stage: many small levels behind L_RARE in these columns (vtail.py)
        k=np.arange(1,200001);s=min(.0100,f[-1])*((V+k)/(V+.5))**-a;m=int(np.searchsorted(np.cumsum(s),R))+1;s=s[:m].copy();return s*R/s.sum()
    if V>=8:
        k=np.arange(1,V+1);w=k>=max(2,V//3);p=np.polyfit(np.log(k[w]),np.log(f[w]),1);a=-p[0];top=min(.0100,float(np.exp(np.polyval(p,np.log(V)))))
    else:a=.25 if R>.8 else .6;top=.0100
    a=float(np.clip(a,amin,amax))
    while True:
        k=np.arange(1,20001);s=top*((V+k)/(V+.5))**-a;q=np.cumsum(s)
        if q[-1]>=R:
            m=int(np.searchsorted(q,R))+1
            if m<=max(3,R/small) or a<=0:break
        a-=.05
    s=s[:m].copy();s*=R/s.sum();return s
def apply(v,s,r):
    v=np.asarray(pd.Series(v).astype(str),dtype=object).copy();w=np.flatnonzero(v=='L_RARE')
    if len(w) and len(s):
        nm=np.array([f'L{q:03d}~{k}' for k,q in enumerate(np.random.default_rng([len(s),len(v)]).integers(0,1000,len(s)))],object);v[w]=nm[r.choice(len(s),len(w),p=s/s.sum())]  # names sort at random places among the visible levels
    return v
def names(s,n):
    '''level names apply() uses for a column of n rows'''
    return [f'L{q:03d}~{k}' for k,q in enumerate(np.random.default_rng([len(s),n]).integers(0,1000,len(s)))]
def merge(v):
    v=np.asarray(pd.Series(v).astype(str),dtype=object).copy();w=np.array(['~' in x or x=='_RARE_' for x in v],bool);v[w]='L_RARE';return v
if __name__=='__main__':
    from src.data import TABLES,read_table
    from scratch.donorlink.smv import hs
    for T in TABLES:
        t=read_table(T);y=np.asarray(t.y);x=t.x[y==0];H=hs(t)
        for c in t.cat:
            v=x[c].astype(str);R=(v=='L_RARE').mean()
            if R<=0:continue
            s=sizes(v);n=s*H;d=s[n<6.5].sum()
            if R>=.02:print(T,c,f'rare {R:.3f} visible {v.nunique()-1} | virtual {len(s)} sizes {s[0]:.4f}..{s[-1]:.4f} | H {H} | share after dropping levels below 6.5 rows {(R-d)/(1-d):.3f}')
