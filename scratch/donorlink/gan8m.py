"""Joins the G8 copies of several training settings (ganset.py with KC=1, one folder per setting) into one pool of a disjoint-worlds batch, in the format of ganz.py: __k = world * number of settings + setting, __r, __c, __p = 1 for the first npool rows of a copy.
A setting whose training diverged on a table (a copy with fewer than MINR rows inside the table's range) is replaced by the default copies of the batch it repairs. usage: gan8m.py POOLSET npool tables DIR1,DIR2,.."""
import sys,subprocess,numpy as np,pandas as pd
from pathlib import Path
MINR=450;OLD=dict(z28='z2',z108='z102',z138='z13',z118='z112',z128='z122')
Z,npool,TB,DS=sys.argv[1],int(sys.argv[2]),sys.argv[3].split(','),sys.argv[4].split(',');S=Path('scratch/donorlink/sim');n=len(DS)
for T in TB:
    o=S/Z/'g8'/f'{T}.parquet';o.parent.mkdir(parents=True,exist_ok=True);fr=[];nt=[]
    for j,d in enumerate(DS):
        x=pd.read_parquet(S/'gset'/d/f'{T}.parquet');k=x['__k'].to_numpy();c=x.groupby('__k').size()
        if (len(c)<8 or c.min()<MINR) and Z not in OLD:
            # new batch: a second run with the default setting takes the place of a setting that failed on this table
            fb=S/'gset'/f'{Z}_fb'/f'{T}.parquet'
            if not fb.exists():subprocess.run([sys.executable,'-W','ignore','scratch/donorlink/ganset.py',f'{Z}_fb:','1',str(5000+int(Z[1:])),'700',T],check=True,stdout=subprocess.DEVNULL)
            y=pd.read_parquet(fb);cy=y.groupby('__k').size()
            if len(cy)==8 and cy.min()>(c.min() if len(c)==8 else 0):x=y;nt.append(f'{d} replaced by a second default run (smallest copy {0 if len(c)<8 else c.min()} -> {cy.min()})')
            k=x['__k'].to_numpy()
        elif len(c)<8 or c.min()<MINR:
            src=S/OLD[Z]/'g8'/f'{T}.parquet' if Z in OLD else S/'gset'/DS[0]/f'{T}.parquet';x=pd.read_parquet(src)
            if Z in OLD:x=x[x['__k'].to_numpy()%3==j].copy();x['__k']=x['__k'].to_numpy()//3
            x=x.drop(columns=[q for q in('__p',) if q in x]);k=x['__k'].to_numpy();nt.append(f'{d} replaced (smallest copy {0 if len(c)<8 else c.min()})')
        assert (x['__r'].to_numpy()==k//2).all() and (x['__c'].to_numpy()==k%2).all() and k.max()==7,(T,d);x['__k']=k*n+j;x['__p']=(x.groupby('__k').cumcount()<npool).astype(int);fr.append(x)
    # a setting that still has a copy with fewer than 30 rows (T12 diverges for every setting) gets the copies of the best setting
    ms=[f.groupby('__k').size().min() for f in fr];bs=int(np.argmax(ms))
    for j in range(n):
        if ms[j]<30 and j!=bs:y=fr[bs].copy();y['__k']=y['__k'].to_numpy()//n*n+j;fr[j]=y;nt.append(f'{DS[j]} replaced by {DS[bs]} (smallest copy {ms[j]} -> {ms[bs]})')
    x=pd.concat(fr,ignore_index=True).sort_values('__k',kind='stable').reset_index(drop=True);c=x.groupby('__k').size();assert len(c)==8*n and c.min()>=30,(T,c.min(),len(c));t=o.with_suffix('.tmp');x.to_parquet(t);t.replace(o);print(Z,T,'copies',len(c),'rows',len(x),'smallest copy',c.min(),*nt,flush=True)
