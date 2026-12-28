"""Fixed settings of the final pipeline that were chosen once in earlier work, in one small file (const.npz), so that a clean copy needs nothing else from older experiments: the names and order of the evidence columns (reference caches b6, b7, b8, x4s), the ranking of the table columns that decides which per-column scores are kept (evidence folders if1n, io1n, ix1n, pr1n; ranking by the reals only), and the first estimate of the two-block cut of generator G2.
usage: mkconst.py pack (main folder) | unpack (clean copy: writes tiny stand-in files with the same names; existing files are never touched) | check DIR (compares column choices from the stand-ins in DIR with the originals)"""
import sys
import numpy as np
from pathlib import Path
from src.data import TABLES
D=Path('scratch/donorlink');F=D/'const.npz';CA=('b6','b7','b8','x4s');DE=('if1n','io1n','ix1n','pr1n')
def pack():
    assert not F.exists(),'const.npz exists';o={}
    for c in CA:
        for T in TABLES:
            for r in range(4):
                a=np.load(D/f'xc/{c}/{T}_{r}.npz',allow_pickle=True);v=dict(n=a['V'].shape[2],nx=int(a['nx']),names=np.array([str(q) for q in a['names']]));v.update(dict(sel=a['sel']) if c=='x4s' else {})
                for k,x in v.items():
                    if r and np.array_equal(o[f'{c}|{T}|0|{k}'],x):continue
                    o[f'{c}|{T}|{r}|{k}']=np.asarray(x)
    for d in DE:
        for T in TABLES:
            for r in range(4):z=np.load(D/f'dens/{d}/{T}_{r}.npz');s=z['sz'];o[f'{d}|{T}|{r}|m']=z['r'][s[1]:s[2]].mean(0);o[f'{d}|{T}|{r}|w']=np.abs(z['w']).max(0)>0;o[f'{d}|{T}|{r}|k']=np.array([z[q].shape[1] for q in('s','n','b')])
    a=np.load('scratch/challenge/cut1.npz')
    for T in TABLES:o[f'cut1|{T}']=a[T]
    np.savez_compressed(F,**o);print('const.npz',F.stat().st_size,'bytes',len(o),'arrays')
def unpack(root='.'):
    a=np.load(F);root=Path(root);get=lambda c,T,r,k:a[f'{c}|{T}|{r}|{k}'] if f'{c}|{T}|{r}|{k}' in a.files else a[f'{c}|{T}|0|{k}'];n=0
    def save(p,**k):
        nonlocal n
        if not p.exists():p.parent.mkdir(parents=True,exist_ok=True);np.savez(p,**k);n+=1
    for T in TABLES:
        for r in range(4):
            for c in CA:e=np.zeros(0,int);save(root/D/f'xc/{c}/{T}_{r}.npz',V=np.zeros((0,0,int(get(c,T,r,'n'))),'f2'),g=e,k=e,nx=int(get(c,T,r,'nx')),names=get(c,T,r,'names'),**(dict(sel=get(c,T,r,'sel')) if c=='x4s' else {}))
            for d in DE:k=a[f'{d}|{T}|{r}|k'];save(root/D/f'dens/{d}/{T}_{r}.npz',sz=np.array([0,0,1,1,1,1,1,1,1]),r=a[f'{d}|{T}|{r}|m'][None],w=a[f'{d}|{T}|{r}|w'][None].astype('f4'),**{q:np.zeros((1,int(v)),'f4') for q,v in zip(('s','n','b'),k)})
    save(root/'scratch/challenge/cut1.npz',**{T:a[f'cut1|{T}'] for T in TABLES});print('written',n,'files')
def check(root):
    import scratch.donorlink.icfeat as I
    so=dict(full='if1n',own='io1n',seq='',oth='ix1n',rf='pr1n');K=[]
    for q in(D/'dens',Path(root)/D/'dens'):
        I.R=q;o={}
        for T in TABLES:rk=I.ranks(T,range(4),so);o[T]=({k:v.tolist() for k,v in rk.items()},[list(I.icfeat(T,r,so,10,5,0,groups='abcef',rk=rk)[0].columns) for r in range(4)])
        K.append(o)
    print('column choices equal in',sum(K[0][T]==K[1][T] for T in TABLES),'of',len(TABLES),'tables');b=0
    for c in CA:
        for T in TABLES:
            for r in range(4):x,y=(np.load(p/D/f'xc/{c}/{T}_{r}.npz',allow_pickle=True) for p in(Path('.'),Path(root)));b+=not(x['V'].shape[2]==y['V'].shape[2] and int(x['nx'])==int(y['nx']) and list(map(str,x['names']))==list(map(str,y['names'])) and (c!='x4s' or np.array_equal(x['sel'],y['sel'])))
    x,y=np.load('scratch/challenge/cut1.npz'),np.load(Path(root)/'scratch/challenge/cut1.npz');print('caches that differ',b,'| cuts that differ',sum(not np.array_equal(x[T],y[T]) for T in TABLES))
if __name__=='__main__':dict(pack=pack,unpack=unpack,check=check)[sys.argv[1]](*sys.argv[2:])
