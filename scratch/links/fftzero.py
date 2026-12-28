"""Given a whole number n per row (hidden group size): is another column (whole + const) / f(n) for some zero point? S(m) = sum over rows exp(2 pi i (k - m) f(n) / P) for all zeros m at once by FFT; also after shuffling n between the rows."""
import sys,pickle,numpy as np,warnings;warnings.filterwarnings('ignore')
from scratch.links.unit3 import codes
FN={'n':lambda n:n,'2n':lambda n:2*n,'3n':lambda n:3*n,'4n':lambda n:4*n,'5n':lambda n:5*n,'6n':lambda n:6*n,'10n':lambda n:10*n,'12n':lambda n:12*n,'n-1':lambda n:n-1,'2(n-1)':lambda n:2*(n-1),'n+1':lambda n:n+1,'2(n+1)':lambda n:2*(n+1),'n-2':lambda n:n-2,'n+2':lambda n:n+2,'n(n-1)':lambda n:n*(n-1),'n(n-1)/2':lambda n:n*(n-1)//2,'n(n+1)':lambda n:n*(n+1),'n^2':lambda n:n*n,'n(n-1)(n-2)':lambda n:n*(n-1)*(n-2),'(n-1)(n-2)':lambda n:(n-1)*(n-2)}
def test(k,n,name='',rg=None,show=.0,jmax=9):
    """k codes, n whole numbers (0 = unknown) -> best results"""
    rg=rg or np.random.default_rng(0);R=[];w=n>1
    if w.sum()<150:return []
    k,n=k[w].astype(np.int64),n[w].astype(np.int64)
    for fn,f in FN.items():
        v=f(n);
        for j in range(3,jmax):
            P=10**j
            if P>30*max(np.ptp(k),1) or P<300:continue
            u=(v>1)&(v<.35*P)
            if u.sum()<150:continue
            def S(vv,kk):
                c=np.zeros(P,np.complex64);np.add.at(c,vv%P,np.exp(2j*np.pi*((kk%P)*(vv%P)%P)/P).astype(np.complex64));s=np.fft.fft(c).real;i=int(s.argmax());return s[i]/len(vv),i
            a,m=S(v[u],k[u]);p=rg.permutation(u.sum());b,_=S(v[u][p],k[u]);e=np.mean(np.sinc(v[u]/P));R.append((a-b,a,b,fn,P,m,int(u.sum()),e))
    R.sort(reverse=True);return R[:3]
