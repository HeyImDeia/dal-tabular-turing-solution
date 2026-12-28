"""Worker module (numpy/sklearn only, no torch): Bayesian Gaussian mixture of one column, as rdt.ClusterBasedNormalizer does it."""
import warnings;warnings.filterwarnings('ignore')
import numpy as np
from sklearn.mixture import BayesianGaussianMixture
def fit(a):
    x,seed=a;x=np.asarray(x,float).reshape(-1,1);b=BayesianGaussianMixture(n_components=min(len(x),10),weight_concentration_prior_type='dirichlet_process',weight_concentration_prior=.001,random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');b.fit(x)
    v=b.weights_>.005;mu=b.means_[v,0];sd=np.sqrt(b.covariances_[v,0,0]);p=b.predict_proba(x)[:,v]+1e-6;p/=p.sum(1,keepdims=True)
    r=np.random.default_rng(seed);c=(p.cumsum(1)>r.random((len(x),1))).argmax(1);return mu,sd,c,np.clip((x[:,0]-mu[c])/(4*sd[c]),-.99,.99)
