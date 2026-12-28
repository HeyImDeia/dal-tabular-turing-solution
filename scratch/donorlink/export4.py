"""Writes submissions/<name> from a finished final step (final1.py): detection column = expit(N/3), generator columns = expit(S/2) (monotone, so the ranking is unchanged and there are no ties at 0 and 1). Refuses to overwrite; format check; checksum; rank correlation with an earlier file. usage: export4.py FINAL NAME.csv [REFERENCE.csv]"""
import sys,hashlib,numpy as np,pandas as pd
from scipy.special import expit
from src.data import SUBS,TABLES,read_table,write_submission,validate_submission
from src.split import split
from scratch.donorlink.cbase import y
fin,name=sys.argv[1:3];ref=sys.argv[3] if len(sys.argv)>3 else None;dst=SUBS/name;assert not dst.exists(),dst
z=np.load(f'scratch/donorlink/final_{fin}.npz');ids=np.concatenate([np.asarray(read_table(T).ids)[split(read_table(T)).query] for T in TABLES]).astype(str);te=y<0;P=np.c_[expit(z['N']/3),expit(z['S']/2)];assert np.isfinite(P).all() and len(ids)==len(P)
out=write_submission(ids[te],P[te],name);d=pd.read_csv(out,dtype={'row_id':str});validate_submission(d);c=list(d.columns[1:]);print(out,len(d),'rows sha256',hashlib.sha256(out.read_bytes()).hexdigest(),'| range',float(d[c].min().min()),float(d[c].max().max()),'nan',int(d.isna().sum().sum()),'distinct values per column',[int(d[k].nunique()) for k in c])
if ref:r=pd.read_csv(SUBS/ref,dtype={'row_id':str});assert (d.row_id==r.row_id).all();print('rank correlation with',ref,{k:round(float(d[k].corr(r[k],method='spearman')),4) for k in c})
