"""Expert-label text fitting and train-normalized daily event features."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from ..config import CONFIG, SEMANTIC, SENTIVENT


def annotation_labels(annotations):
    labels = set()
    for event in annotations:
        if event["kind"] != "event" or not event["event_type"]:
            continue
        parent = event["event_type"]
        labels.add("type::" + parent)
        if event["event_subtype"]:
            labels.add("subtype::" + parent + "::" + event["event_subtype"])
    return labels


def hierarchy(scores, labels):
    result = np.asarray(scores).copy()
    indices = {label: i for i, label in enumerate(labels)}
    for i, label in enumerate(labels):
        if label.startswith("subtype::"):
            parent = "type::" + label.split("::")[1]
            result[:, i] = np.minimum(result[:, i], result[:, indices[parent]])
    return result


def fit(corpus=SENTIVENT, output=SEMANTIC):
    output = Path(output)
    if (output / "lexical.joblib").exists():
        raise FileExistsError("Semantic model already exists.")
    frame = pd.read_parquet(Path(corpus) / "train.parquet")
    annotations = [annotation_labels(value) for value in frame.annotations]
    labels = sorted(set().union(*annotations))
    target = np.array([[label in value for label in labels] for value in annotations])
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30_000, sublinear_tf=True, dtype=np.float32)
    model = OneVsRestClassifier(LogisticRegression(C=1., solver="liblinear", class_weight="balanced", max_iter=250, random_state=CONFIG["seed"]))
    model.fit(vectorizer.fit_transform(frame.text), target)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(vectorizer=vectorizer, model=model, labels=labels), output / "lexical.joblib", compress=3)
    return {"training_rows": len(frame), "labels": len(labels)}


def encode(ledger, calendar, tickers, train_rows, counts, semantic=SEMANTIC):
    """Aggregate every frozen ledger source at its aligned cutoff; no outcome eligibility mask."""
    semantic = joblib.load(Path(semantic) / "lexical.joblib")
    codes, titles = pd.factorize(ledger.normalized_title, sort=False)
    scores = np.empty((len(titles), len(semantic["labels"])), np.float32)
    for start in range(0, len(titles), 4096):
        scores[start:start + 4096] = hierarchy(semantic["model"].predict_proba(semantic["vectorizer"].transform(titles[start:start + 4096])), semantic["labels"])
    daily = np.zeros((len(tickers), len(calendar), scores.shape[1]), np.float32)
    stock = pd.Index(tickers).get_indexer(ledger.ticker)
    aligned = ledger.aligned_date_pos.to_numpy()
    np.add.at(daily, (stock, aligned), scores[codes])
    daily /= np.maximum(counts[..., None], 1)
    history = []
    for first, last in ((1, 2), (3, 5), (6, 10)):
        value = np.zeros_like(daily)
        for lag in range(first, last + 1):
            value[:, lag:] += daily[:, :-lag] / (last - first + 1)
        history.append(value)
    raw = np.concatenate([daily, *history], axis=2)
    dates, owners = train_rows.date_pos.to_numpy(), train_rows.stock_pos.to_numpy()
    source = raw[owners, dates]
    mean, std = source.mean(0), np.maximum(source.std(0), 1e-5)
    scaled = np.clip((raw - mean) / std, -10, 10)
    pca = PCA(n_components=CONFIG["event_pcs"], svd_solver="randomized", random_state=CONFIG["seed"])
    pca.fit(scaled[owners, dates])
    event = pca.transform(scaled.reshape(-1, scaled.shape[-1])).reshape(len(tickers), len(calendar), -1).transpose(1, 0, 2).astype(np.float32)
    return event
