"""Does the spread use N or N-1? For tables with a known N: (N or N-1)/d^2 + N k0^2 against integers with the parity of N k0, for columns whose error allows it"""
import numpy as np,re
from scratch.links.latn2 import cols
K={'T27':2788,'T30':3498,'T32':4479,'T15':4506,'T33':3951,'T35':4716,'T04':4791,'T07':3290,'T18':2066,'T12':4383,'T08':7707,'T01':4585,'T31':5305,'T28':5398,'T19':4592,'T21':2257,'T34':4636}
Z={0:[],1:[]}
for T,N in K.items():
    t,y,G=cols(T,N)
    for c,d,k0,se,mr,n,rs,sd in G:
        V=N/d**2;e=np.sqrt((2*V*sd)**2+(2*N*k0*se)**2+.01**2)
        if e>.35:continue
        par=int(np.rint(N*k0))%2
        for dd in(0,1):w=(N-dd)/d**2+N*k0**2;h=(w-par)/2;g=2*abs(h-np.rint(h));Z[dd].append(g/e)
        print(T,c,'step %.5f'%d,'error of the sum of squares %.3f'%e,'distance ddof 0: %.3f ddof 1: %.3f'%tuple(2*abs((((N-dd)/d**2+N*k0**2-par)/2)-np.rint(((N-dd)/d**2+N*k0**2-par)/2)) for dd in(0,1)))
for dd in Z:z=np.array(Z[dd]);print('ddof',dd,'columns',len(z),'mean squared distance / error^2 %.2f'%np.mean(z**2),'median |z| %.2f'%np.median(z))
