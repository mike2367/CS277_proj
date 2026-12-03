"""Matched financial relation forests and archival prediction."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from ..config import CONFIG, OUT
from ..graph.relations import relation_moments
from ..labels.evaluation import score
from ..labels.intervals import peak_bins

ARMS = ("graph", "self", "rewired", "global", "local")


def forest(classifier=True, leaf=None):
    cls=RandomForestClassifier if classifier else RandomForestRegressor
    return cls(n_estimators=CONFIG['trees'],min_samples_leaf=leaf or CONFIG['leaf'],
        max_features='sqrt',n_jobs=CONFIG['threads'],random_state=CONFIG['seed'])


def probability(model,x,width):
    scores=np.zeros((len(x),width))
    scores[:,np.asarray(model.classes_,dtype=int)]=model.predict_proba(x)
    return scores


def censored_targets(length,censored,prior):
    length = np.asarray(length)[:, None]
    support=np.arange(1,12)
    result = np.where(np.asarray(censored)[:, None], prior * (support >= length), support == length)
    return result / np.maximum(result.sum(axis=1, keepdims=True), 1e-12)


def duration_prior(length, censored):
    prior = np.full((len(length), 11), 1 / 11)
    for _ in range(30):
        prior[:] = (censored_targets(length, censored, prior).sum(0) + .1) / (len(length) + 1.1)
    return prior


def fit_conditional(x,rows):
    """A joint onset/sign head, censored latent-duration head and discrete peak CDF."""
    hit=rows.delta.eq(1).to_numpy();r=rows.loc[hit];xp=x[hit]
    if not hit.any():
        raise ValueError("Conditional fitting requires training anomalies.")
    joint=(r.T_on.to_numpy(int)-1)*2+(r.R.to_numpy()>0)
    joint_model=forest(leaf=30).fit(xp,joint.astype(int))
    length=r.duration.to_numpy(int);censor=r.right_censored.to_numpy(bool)
    prior = duration_prior(length, censor)
    for _ in range(CONFIG['duration_em_steps']):
        duration_model=forest(False,leaf=30).fit(xp,censored_targets(length,censor,prior))
        prior=duration_model.predict(xp)
    bin_id, support = peak_bins(r.v_peak.to_numpy(), np.ones(len(r), bool))
    intensity_model=forest(leaf=30).fit(xp,bin_id)
    result={'joint':joint_model,'duration':duration_model,'intensity':intensity_model,'support':support}
    return result


def conditional_predictions(model,x):
    joint=probability(model['joint'],x,20)
    duration=np.maximum(model['duration'].predict(x),0)
    duration/=duration.sum(axis=1,keepdims=True)
    intensity=probability(model['intensity'],x,len(model['support']))
    return {'joint':joint,'duration':duration,'intensity':intensity,'support':model['support']}


def empirical_prior(data):
    rows = data["rows"]; train = rows.split.eq("train").to_numpy(); hit = train & (data["target"] == 1)
    joint = (np.bincount(data["joint"][hit], minlength=20) + .5).astype(float); joint /= joint.sum()
    prior = duration_prior(data["duration"][hit] + 1, data["censored"][hit])
    intensity = (np.bincount(data["intensity"][hit], minlength=len(data["support"])) + .5).astype(float); intensity /= intensity.sum()
    return {"occurrence": float(data["target"][train].mean()), "joint": joint, "duration": prior[0], "intensity": intensity}


def global_prediction(data, split, prior=None):
    rows = data["rows"]; take = rows.split.eq(split).to_numpy(); prior = empirical_prior(data) if prior is None else prior
    n = int(take.sum())
    return take, np.full(n, prior["occurrence"]), {"joint": np.tile(prior["joint"], (n, 1)), "duration": np.tile(prior["duration"], (n, 1)), "intensity": np.tile(prior["intensity"], (n, 1)), "support": data["support"]}


def features(data, local, arm):
    direct = local[data["day"], data["stock"]]
    if arm == "local":
        return direct
    if arm == "graph":
        relations = data["relations"]
    elif arm == "rewired":
        relations = data["rewired_relations"]
    elif arm == "self":
        eye = np.broadcast_to(np.eye(local.shape[1], dtype=np.float32), data["graph"].shape)
        relations = np.stack([eye, eye], axis=-1)
    elif arm == "global":
        relations = np.stack([data["global_graph"], data["global_graph"]], axis=-1)
    else:
        raise ValueError("Unknown forest arm: " + arm)
    moments = np.concatenate([relation_moments(local, relations[..., c]) for c in range(2)], axis=2)
    return np.concatenate([direct, moments[data["day"], data["stock"]]], axis=1).astype(np.float32)


def train(output=OUT):
    output = Path(output)
    if any((output / name).exists() for name in ("models.joblib", "predictions.npz", "metrics.csv")):
        raise FileExistsError("Financial forest fits already exist.")
    design = joblib.load(output / "design.joblib")
    data, local = design["data"], design["local"]
    rows = data["rows"]
    train_mask = rows.split.eq("train").to_numpy()
    prior = empirical_prior(data)
    records, models = [], {}
    predictions = {"alignment_row_id": rows.alignment_row_id.to_numpy()}
    for split in ("validation", "reused"):
        take, p, cp = global_prediction(data, split, prior)
        records.append({"arm": "global_prior", "split": split, **score(rows.loc[take], p, cp)})
    for arm in ARMS:
        x = features(data, local, arm)
        occurrence = forest().fit(x[train_mask], rows.loc[train_mask, "delta"].astype(int))
        conditional = fit_conditional(x[train_mask], rows.loc[train_mask])
        p, cp = probability(occurrence, x, 2)[:, 1], conditional_predictions(conditional, x)
        models[arm] = {"occurrence": occurrence, "conditional": conditional}
        predictions["occurrence_" + arm] = p
        predictions.update({name + "_" + arm: cp[name] for name in ("joint", "duration", "intensity")})
        predictions["support"] = cp["support"]
        for split in ("validation", "reused"):
            take = rows.split.eq(split).to_numpy()
            prediction = {key: value[take] if key != "support" else value for key, value in cp.items()}
            records.append({"arm": arm, "split": split, **score(rows.loc[take], p[take], prediction)})
    joblib.dump(models, output / "models.joblib", compress=3)
    np.savez_compressed(output / "predictions.npz", **predictions)
    pd.DataFrame(records).to_csv(output / "metrics.csv", index=False)
    return records


def predict(alignment_row_id, output=OUT):
    with np.load(Path(output) / "predictions.npz", allow_pickle=False) as prediction:
        index = np.flatnonzero(prediction["alignment_row_id"] == alignment_row_id)
        if len(index) != 1:
            raise ValueError("Unknown alignment row.")
        i = int(index[0])
        return {"alignment_row_id": int(alignment_row_id),
                "p_graph": float(prediction["occurrence_graph"][i]),
                **{name: prediction[name + "_graph"][i].tolist() for name in ("joint", "duration", "intensity")},
                "support": prediction["support"].tolist()}
