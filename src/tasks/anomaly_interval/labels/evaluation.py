"""One scoring implementation for forests and baseline predictions."""
import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def discrete_crps(probability,support,actual):
    probability=np.asarray(probability)
    support=np.asarray(support)
    first=(probability*np.abs(support[None,:]-np.asarray(actual)[:,None])).sum(axis=1)
    distances=np.abs(support[:,None]-support[None,:])
    return first-.5*np.einsum('ni,ij,nj->n',probability,distances,probability)


def conditional_metrics(rows,prediction):
    hit=rows.delta.eq(1).to_numpy();positive=rows.loc[hit]
    if not hit.any():return {k:float('nan') for k in
        ('conditional_joint_nll','censored_duration_nll','intensity_crps')}
    joint=prediction['joint'][hit];duration=prediction['duration'][hit]
    state=(positive.T_on.to_numpy(int)-1)*2+(positive.R.to_numpy()>0)
    mass=joint[np.arange(len(positive)),state.astype(int)]
    observed=positive.duration.to_numpy(int)
    survival=(duration*(np.arange(1,12)>=observed[:,None])).sum(axis=1)
    point=duration[np.arange(len(positive)),observed-1]
    likelihood=np.where(positive.right_censored.to_numpy(bool),survival,point)
    return {'conditional_joint_nll':float(-np.log(np.clip(mass,1e-12,1)).mean()),
            'censored_duration_nll':float(-np.log(np.clip(likelihood,1e-12,1)).mean()),
            'intensity_crps':float(discrete_crps(prediction['intensity'][hit],prediction['support'],positive.v_peak).mean())}


def score(rows, probability, prediction=None, rank_only=False):
    """Proper losses and ranking scores on one chronological split."""
    y = rows.delta.to_numpy(int)
    probability = np.asarray(probability, dtype=float)
    if not rank_only: probability = np.clip(probability, 1e-9, 1 - 1e-9)
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "brier": float("nan") if rank_only else float(np.mean((probability - y) ** 2)),
        "log_loss": float("nan") if rank_only else float(log_loss(y, probability, labels=[0, 1])),
        "ap": float(average_precision_score(y, probability)),
        "auroc": float(roc_auc_score(y, probability)),
        **(conditional_metrics(rows, prediction) if prediction is not None else {}),
    }
