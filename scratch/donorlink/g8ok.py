"""Which cached rows may be used: in batches z200-z231 only every third CTGAN copy was made with the default setting that fits the real generator (gan8m.py: copy number mod 3 = 0 default, 1 and 2 smaller learning rate with batches of 200 / 100); the six tables of ganz.py have default copies only. From z232 on every copy is a default run.
env DM (0; sum of the bits of scratch/links/dmask.py, 32 = simulated rows that equal a known, test or labelled row of the table outside of the hidden sample of their own world): these simulated rows are left out as well. No row occurs twice in a competition table, so such rows cannot exist among the synthetic rows; only for the detectors (the ratio between two generators does not change). Needs the marks scratch/links/dm/z<N>_<T>.npy.
keep(cache, table, g, k) -> mask"""
import os,re,numpy as np
DM=int(os.environ.get('DM') or 0)
ALL=('T13','T16','T20','T28','T33','T38')
def number(cache):
    m=re.match(r'(?:c9)?z(\d+?)(?:8a|7t)?$',cache);return int(m.group(1)) if m else -1
def keep(cache,T,g,k):
    N=number(cache);g=np.asarray(g);ok=np.ones(len(g),bool)
    if 200<=N<=231 and T not in ALL:m=g==8;ok[m]=(np.asarray(k)[m].astype(int)-1000-1000*N)%3==0
    if DM:m=np.load(f'scratch/links/dm/z{N}_{T}.npy');assert len(m)==len(g),(cache,T,len(m),len(g));ok&=~((g>0)&(g<10)&((m&DM)>0))
    return ok
