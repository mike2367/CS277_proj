"""Stock relations and their matched controls."""
import numpy as np


def normalized(a):
    return np.divide(a, a.sum(-1, keepdims=True), out=np.zeros_like(a, dtype=float),
                     where=a.sum(-1, keepdims=True) > 0)


def rewire_relation(a, seed=277):
    """Permute each recipient's nonself sources, preserving its positive weight multiset."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(a)
    for day in range(len(a)):
        n = a.shape[1]
        for target in range(n):
            weights = a[day, target]
            count = int((weights > 0).sum())
            if count:
                chosen = rng.permutation(np.flatnonzero(np.arange(n) != target))[:count]
                out[day, target, chosen] = weights[weights > 0]
    return out


def correlation_graph(history,k=8):
    """Nonself strongest positive correlations; caller supplies only past returns."""
    x=np.asarray(history,float);valid=np.isfinite(x)
    mean=np.divide(np.nansum(x,axis=1),valid.sum(1),out=np.zeros(len(x)),where=valid.sum(1)>0)
    centered=np.where(valid,x-mean[:,None],0)
    norm=np.linalg.norm(centered,axis=1)
    corr=np.divide(centered@centered.T,norm[:,None]*norm[None,:],out=np.zeros((len(x),len(x))),where=(norm[:,None]*norm[None,:])>0)
    eligible=(valid.sum(1)>=40);corr*=eligible[:,None]&eligible[None,:]
    np.fill_diagonal(corr,0);corr=np.maximum(corr,0)
    order=np.argsort(-corr,axis=1,kind='stable');mask=np.zeros_like(corr,bool)
    np.put_along_axis(mask,order[:,:k],True,axis=1)
    return corr*mask


def relation_moments(features, relation):
    """Weighted source mean, dispersion and source-minus-target contrast for one relation."""
    mean = np.einsum("tij,tjf->tif", relation, features)
    second = np.einsum("tij,tjf->tif", relation, features ** 2)
    dispersion = np.sqrt(np.maximum(second - mean ** 2, 0))
    return np.concatenate([mean, dispersion, mean - features], axis=2)
