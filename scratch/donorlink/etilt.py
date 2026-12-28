"""Exponential tilt of a generator's average simulated density towards the rows of one table: p_actual(x) = p_avg(x) exp(th.phi(x)) / Z(th). phi = one-hot column codes (categories, quantile bins) and/or copy-classifier log-ratios; Gaussian prior on th with variances from the spread between simulated copies; MAP by Newton on the (weighted) group rows. The joint fit accounts for correlated columns, unlike a product of column ratios."""
import numpy as np
from scipy.special import logsumexp
def onehot(C,K,keep=None):
    n=len(C);F=[]
    for j,Kj in enumerate(K):
        for v in range(Kj):F.append(C[:,j]==v)
    F=np.array(F,dtype='f4').T
    return F if keep is None else F[:,keep]
def feats(X,k,K,Q,kmin=.01,shr=1.):
    """base rows X (codes) with copy ids k -> standardised design for base and query rows, prior variances 1 after scaling"""
    A,B=onehot(X,K),onehot(Q,K);p=A.mean(0);keep=(p>kmin)&(p<1-kmin);A,B,p=A[:,keep],B[:,keep],p[keep];ks,c=np.unique(k,return_inverse=True);n=np.bincount(c);M=np.zeros((len(ks),A.shape[1]));np.add.at(M,c,A);M/=n[:,None];v=((M-M.mean(0))**2).sum(0)/max(len(ks)-1,1)-p*(1-p)*np.mean(1/n);v=np.maximum(v,0)/(p*(1-p))**2;s=np.sqrt(v);k2=s>1e-3
    return (A[:,k2]-p[k2])*s[k2]*shr,(B[:,k2]-p[k2])*s[k2]*shr
def fit(A,G,u,it=12,temp=1.):
    """MAP of th ~ N(0,1): max sum_i u_i th.G_i - n log mean_b exp(th.A_b) - |th|^2/2"""
    n=u.sum()*temp;g=(u[:,None]*G).sum(0)/u.sum();th=np.zeros(A.shape[1]);f=lambda t:n*(t@g-(logsumexp(A@t)-np.log(len(A))))-.5*t@t;v0=f(th)
    for _ in range(it):
        a=A@th;w=np.exp(a-logsumexp(a));m=w@A;H=n*((A*w[:,None]).T@A-np.outer(m,m))+np.eye(len(th));d=np.linalg.solve(H,n*(g-m)-th);s=1.
        while s>1e-3:
            t=th+s*d;v=f(t)
            if v>v0-1e-9:break
            s*=.5
        if s<=1e-3 or abs(v-v0)<1e-4:th=t if s>1e-3 else th;break
        th,v0=t,v
    return th,logsumexp(A@th)-np.log(len(A))
