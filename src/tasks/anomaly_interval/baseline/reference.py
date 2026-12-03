"""Fixed occurrence baselines on the same financial design and train split."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from ..config import CONFIG, OUT
from ..labels.evaluation import score
from .forest import forest, probability


def fit(output=OUT / "baselines", prepared=OUT):
    """Fit fixed occurrence baselines on the same financial rows and train mask."""
    output = Path(output)
    if (output / "metrics.csv").exists():
        raise FileExistsError("Baseline fits already exist.")
    design = joblib.load(Path(prepared) / "design.joblib")
    data = design["data"]
    rows = data["rows"]
    x = design["local"][data["day"], data["stock"]]
    masks = {name: rows.split.eq(name).to_numpy() for name in ("train", "validation", "reused")}
    train, y = masks["train"], rows.delta.to_numpy(int)
    recipes = {
        "Price statistics + RF": forest(),
        "Local features + Linear": make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=500, random_state=CONFIG["seed"])),
        "LightGBM": LGBMClassifier(objective="binary", n_estimators=300, learning_rate=.03, num_leaves=15, min_child_samples=100, subsample=.8, colsample_bytree=.8, reg_lambda=1., random_state=CONFIG["seed"], n_jobs=CONFIG["threads"], verbosity=-1),
        "XGBoost": XGBClassifier(objective="binary:logistic", n_estimators=300, learning_rate=.03, max_depth=3, min_child_weight=20, subsample=.8, colsample_bytree=.8, reg_lambda=1., tree_method="hist", random_state=CONFIG["seed"], n_jobs=CONFIG["threads"], eval_metric="logloss"),
        "Isolation Forest": IsolationForest(n_estimators=100, n_jobs=CONFIG["threads"], random_state=CONFIG["seed"]),
    }
    metrics = pd.read_csv(Path(prepared) / "metrics.csv")
    records = metrics[metrics.arm.eq("local")].drop(columns="arm").assign(model="Local features + RF", rank_only=False).to_dict("records")
    predictions = {"alignment_row_id": rows.alignment_row_id.to_numpy()}
    with np.load(Path(prepared) / "predictions.npz") as saved:
        np.testing.assert_array_equal(saved["alignment_row_id"], predictions["alignment_row_id"])
        predictions["Local features + RF"] = saved["occurrence_local"]
    for name, model in recipes.items():
        inputs = x[:, :8] if name == "Price statistics + RF" else x
        model.fit(inputs[train], y[train])
        rank_only = name == "Isolation Forest"
        p = -model.score_samples(inputs) if rank_only else probability(model, inputs, 2)[:, 1]
        predictions[name] = p
        for split in ("validation", "reused"):
            take = masks[split]
            metrics = score(rows.loc[take], p[take], rank_only=rank_only)
            records.append({"model": name, "split": split, "rank_only": rank_only, **metrics})
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(recipes, output / "models.joblib", compress=3)
    np.savez_compressed(output / "predictions.npz", **predictions)
    pd.DataFrame(records).to_csv(output / "metrics.csv", index=False)
    return records
