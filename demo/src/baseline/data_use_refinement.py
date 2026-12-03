"""Pre-score comparisons for finer headline partitions and overlapping themes."""

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from demo.src.baseline import data_use_experiment as first
from demo.src.baseline.data_use_features import EVENT_COLUMNS, MIN_TITLE_SUPPORT, causal_event_rows
from demo.src.baseline.graph_prediction_experiment import LAG_BINS, PRED_COLUMNS, SEED, score_predictions


TYPED_TOPICS, UNTYPED_TOPICS = 4, 32
ARMS = {
    'rf_refined': (*first.TEXT, 'refined'),
    'rf_refined_graph': (*first.TEXT, 'refined', 'graph'),
    'rf_refined_self': (*first.TEXT, 'refined', 'self'),
    'rf_refined_rewired': (*first.TEXT, 'refined', 'rewired'),
    'rf_theme': (*first.FINE, 'themes'),
    'rf_hash55': (*first.TEXT, 'hash55'),
}
CONTRASTS = (
    ('rf_refined', 'rf_fine'), ('rf_refined_graph', 'rf_refined'),
    ('rf_refined_graph', 'rf_refined_self'), ('rf_refined_graph', 'rf_refined_rewired'),
    ('rf_theme', 'rf_fine'), ('rf_fine', 'rf_hash55'),
)
TRANSACTION = r'\b(?:merger|acquisitions?|acquir\w+|buyouts?|takeovers?)\b'
THEMES = {
    'eps': r'\b(?:eps|earnings per share)\b',
    'revenue': r'\b(?:revenues?|net sales|top line)\b',
    'guidance': r'\b(?:guidance|outlook|forecast\w*)\b',
    'definitive_ma': rf'(?=.*{TRANSACTION}).*\b(?:agrees? to|agreed to|definitive|signs?|signed|announces?|announced)\b',
    'speculative_ma': rf'(?=.*{TRANSACTION}).*\b(?:in talks|weighs?|considers?|rumou?rs?|potential|reportedly|could|mulls?)\b',
    'completed_ma': rf'(?=.*{TRANSACTION}).*\b(?:complet\w+|finaliz\w+|closed|closes)\b',
    'analyst_action': r'\b(?:upgrad\w+|downgrad\w+|initiates coverage|price target|cuts? to sell)\b',
    'capital_return': r'\b(?:dividends?|buybacks?|repurchas\w+)\b',
    'litigation': r'\b(?:lawsuits?|class action|settlements?|court ruling|su(?:e|es|ing|ed))\b',
    'product_operations': r'\b(?:product launch|launches|unveils?|production|factory|outages?|recalls?|supply chain)\b',
    'distress_debt': r'\b(?:debt|bankrupt\w*|insolven\w+|chapter 11|bond offering|defaults? on)\b',
    'macro_policy': r'\b(?:federal reserve|fed|fomc|rate (?:hike|cut)|inflation|tariffs?|monetary policy)\b',
}


def theme_matches(titles):
    return np.column_stack([titles.str.contains(pattern, flags=re.I, na=False) for pattern in THEMES.values()])


def refined_topics(events, coarse_codes, title_ids, titles, known, vectors):
    """Fit fixed within-parent cluster counts on distinct observable training titles."""
    train = events['split'].eq('train').to_numpy()
    coarse = events['event_code'].to_numpy()
    nodes = np.full(len(events), -1, dtype=np.int16)
    names, states, audit = [], {}, {}
    day_positions = events[['news_stock_pos', 'date_pos']].to_numpy()
    for parent in (*coarse_codes, 'Z0'):
        positions = np.flatnonzero(coarse == parent)
        ids = title_ids[positions]
        train_ids = np.unique(ids[train[positions] & known[ids]])
        n_clusters = UNTYPED_TOPICS if parent == 'Z0' else TYPED_TOPICS
        model, kept, default = None, np.array([], dtype=int), -1
        support = np.zeros(n_clusters, dtype=int)
        membership = np.full(len(positions), -1, dtype=int)
        if len(train_ids) >= n_clusters * MIN_TITLE_SUPPORT:
            model = MiniBatchKMeans(n_clusters=n_clusters, batch_size=2048, n_init=1,
                                    max_iter=35, random_state=SEED).fit(vectors[train_ids])
            support = np.bincount(model.labels_, minlength=n_clusters)
            kept = np.flatnonzero(support >= MIN_TITLE_SUPPORT)
            if parent != 'Z0' and len(kept) != n_clusters:
                kept = np.array([], dtype=int)
            if kept.size:
                membership[known[ids]] = model.predict(vectors[ids[known[ids]]])
                if parent != 'Z0':
                    default = int(kept[support[kept].argmax()])
                    membership[~known[ids]] = default
        groups = [(f'{parent}_topic_{cluster:02d}', membership == cluster) for cluster in kept]
        if parent == 'Z0' or not kept.size:
            groups.append((f'{parent}_fallback', ~np.isin(membership, kept)))
        records = []
        for index, (name, member) in enumerate(groups):
            names.append(name)
            nodes[positions[member]] = len(names) - 1
            selected = positions[member & train[positions]]
            unique = np.unique(title_ids[selected])
            unique = unique[titles[unique] != '']
            examples = unique[:3]
            if index < kept.size:
                similarity = vectors[unique] @ model.cluster_centers_[kept[index]]
                examples = unique[np.argsort(-similarity, kind='stable')[:3]]
            records.append({'node': name, 'train_unique_titles': int(len(unique)),
                            'train_headlines': int(len(selected)),
                            'train_ticker_days': int(len(np.unique(day_positions[selected], axis=0))),
                            'example_training_titles': titles[examples].tolist()})
        states[parent] = {'clusterer': model if kept.size else None, 'kept': kept, 'oov_default': default}
        audit[parent] = {'train_known_unique_titles': int(len(train_ids)), 'prepool_support': support.tolist(),
                         'nodes': records}
    if (nodes < 0).any():
        raise ValueError('Encountered an undeclared parent code.')
    return nodes, names, states, audit


def hash_topics(events, title_ids, titles, known, vectors, article):
    """Replace lexical assignment in supported first-study children by a fixed title hash."""
    prefix = f'{SEED}:'.encode()
    title_hash = np.fromiter((int.from_bytes(hashlib.sha256(prefix + title.encode()).digest()[:8], 'little')
                              for title in titles), dtype=np.uint64, count=len(titles))
    names = article['fine_codes']
    positions_by_name = {name: index for index, name in enumerate(names)}
    coarse = events['event_code'].to_numpy()
    nodes = np.full(len(events), -1, dtype=np.int16)
    for parent, state in article['parents'].items():
        positions = np.flatnonzero(coarse == parent)
        ids = title_ids[positions]
        kept = state['kept_topics']
        fallback = 'Z0_rare_or_unassigned' if parent == 'Z0' else f'{parent}_fallback'
        if not len(kept):
            nodes[positions] = positions_by_name[fallback]
            continue
        assigned = known[ids].copy()
        default = state['out_of_vocabulary_default_topic']
        if parent == 'Z0' and len(kept) < state['clusterer'].n_clusters:
            assigned[assigned] = np.isin(state['clusterer'].predict(vectors[ids[assigned]]), kept)
        children = np.array([positions_by_name[f'{parent}_topic_{child:02d}'] for child in kept])
        nodes[positions[assigned]] = children[(title_hash[ids[assigned]] % len(children)).astype(int)]
        unspecified = fallback if default == -1 else f'{parent}_topic_{default:02d}'
        nodes[positions[~assigned]] = positions_by_name[unspecified]
    if (nodes < 0).any():
        raise ValueError('Encountered an undeclared hash parent code.')
    return nodes, names


def activity_blocks(counts, day_lags, names):
    windows = [day_lags[:, first_day:last_day + 1] for first_day, last_day in LAG_BINS]
    current = counts[day_lags[:, 0]]
    history = np.stack([(counts[days] > 0).mean(axis=1, dtype=np.float32) for days in windows], axis=2)
    features = np.column_stack([np.log1p(current), *history.transpose(2, 0, 1)]).astype(np.float32)
    bins = ['current', *(f'lag_{a}_{b}' for a, b in LAG_BINS)]
    return features, (current > 0).astype(np.float32), history, [f'{b}_{name}' for b in bins for name in names]


def prepare(base, main, out):
    if (main / 'metrics.csv').exists() or (main / 'predictions.parquet').exists():
        raise ValueError('Refinement preparation requires the main forecasts to remain unscored.')
    if out.exists():
        raise FileExistsError(out)
    started = perf_counter()
    main_protocol = json.loads((main / 'protocol.json').read_text(encoding='utf-8'))
    main_freeze = json.loads((main / 'frozen_checkpoints.json').read_text(encoding='utf-8'))
    main_hash = {name: first.sha(main / name) for name in
                 ('protocol.json', 'design.npz', 'feature_transforms.joblib', 'frozen_checkpoints.json')}
    if (main_hash['design.npz'] != main_protocol['design_sha256']
            or main_hash['feature_transforms.joblib'] != main_protocol['transforms_sha256']
            or main_hash['protocol.json'] != main_freeze['protocol_sha256']):
        raise ValueError('Main inputs do not match their frozen protocol.')
    article = joblib.load(main / 'feature_transforms.joblib')['article']
    rows = first.read_rows(base)
    with np.load(main / 'design.npz', allow_pickle=False) as design:
        np.testing.assert_array_equal(design['row_id'], rows.row_id)
    with np.load(base / 'full_panel.npz') as panel:
        calendar = pd.DatetimeIndex(panel['calendar'].astype('datetime64[ns]'))
        tickers, coarse = panel['tickers'], panel['codes'].tolist()
    events, news_audit = causal_event_rows(pd.read_parquet(base / 'events.parquet', columns=EVENT_COLUMNS),
                                          calendar, tickers)
    if news_audit != main_protocol['feature_audit']['news']:
        raise ValueError('Refinement news availability differs from the main study.')
    title_ids, title_index = pd.factorize(events['normalized_title'], sort=False)
    titles = title_index.to_numpy()
    terms = article['vectorizer'].transform(titles)
    vectors = article['svd'].transform(terms).astype(np.float32)
    known = np.asarray(terms.getnnz(axis=1) > 0).ravel()
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1)[:, None], 1e-12)
    nodes, names, state, node_audit = refined_topics(events, coarse, title_ids, titles, known, vectors)
    hashed, hash_names = hash_topics(events, title_ids, titles, known, vectors, article)

    day_count = len(calendar) * len(tickers)
    day_id = events.news_stock_pos.to_numpy() * len(calendar) + events.date_pos.to_numpy()
    row_date = rows.date_pos.to_numpy()
    row_day = rows.news_stock_pos.to_numpy() * len(calendar) + row_date
    lag = np.arange(LAG_BINS[-1][-1] + 1)
    day_lags = np.where(row_date[:, None] >= lag, row_day[:, None] - lag, day_count)
    count_shape = (day_count + 1, len(names))
    counts = np.bincount(day_id * len(names) + nodes, minlength=np.prod(count_shape)).reshape(count_shape)
    refined, current, history, refined_names = activity_blocks(counts, day_lags, names)
    del counts
    hash_shape = (day_count + 1, len(hash_names))
    counts = np.bincount(day_id * len(hash_names) + hashed, minlength=np.prod(hash_shape)).reshape(hash_shape)
    hash55, _, _, hash_feature_names = activity_blocks(counts, day_lags, hash_names)
    del counts
    flags = theme_matches(events['title'])
    theme_counts = np.column_stack([np.bincount(day_id[mask], minlength=day_count + 1) for mask in flags.T])
    themes, _, _, theme_names = activity_blocks(theme_counts, day_lags, THEMES)
    train = rows.split.eq('train').to_numpy()
    coefficients = first.fine_graph(current, history, train, first.CONFIG['graph'])
    graph_features, graph_state, graph_audit = first.encode_graphs(current, history, coefficients, train)
    blocks = {'refined': refined, 'themes': themes, 'hash55': hash55, **graph_features}
    if any(not np.isfinite(values).all() for values in blocks.values()):
        raise ValueError('Nonfinite features in refinement design.')

    out.mkdir(parents=True)
    np.savez(out / 'design.npz', row_id=rows.row_id.to_numpy(), **blocks)
    joblib.dump({'nodes': names, 'parents': state, 'graph': graph_state, 'themes': THEMES,
                 'feature_names': {'refined': refined_names, 'themes': theme_names, 'hash55': hash_feature_names}},
                out / 'feature_transforms.joblib', compress=3)
    train_event = events.split.eq('train').to_numpy()
    node_width = np.bincount(hashed[train_event], minlength=len(hash_names)).tolist()
    audit = {'fine_nodes': node_audit, 'graph': graph_audit,
             'theme_train_headline_counts': dict(zip(THEMES, flags[train_event].sum(axis=0).tolist())),
             'train_headlines_multiple_themes': int((flags[train_event].sum(axis=1) > 1).sum()),
             'hash_train_headlines': dict(zip(hash_names, node_width)), 'news': news_audit}
    protocol = {'created_utc': datetime.now(timezone.utc).isoformat(), 'arms': ARMS, 'contrasts': CONTRASTS,
                'typed_clusters': TYPED_TOPICS, 'untyped_clusters': UNTYPED_TOPICS,
                'minimum_unique_train_title_support': MIN_TITLE_SUPPORT, 'theme_patterns': THEMES,
                'seed': SEED, 'head': first.CONFIG['forest'], 'training_rows': int(train.sum()),
                'hash': 'SHA256(seed + colon + normalized title), first 8 bytes little-endian modulo supported '
                        'children in fixed main parent. Unassigned policy preserved; marginals may differ.',
                'graph': first.CONFIG['graph'], 'block_widths': {key: value.shape[1] for key, value in blocks.items()},
                'main_hash': main_hash, 'source_hash': first.sha(Path(__file__)),
                'labels_hash': main_protocol['source_sha256']['labels.parquet'],
                'design_hash': first.sha(out / 'design.npz'),
                'transforms_hash': first.sha(out / 'feature_transforms.joblib'),
                'audit': audit, 'prepare_seconds': perf_counter() - started}
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    print(f'Prepared {len(names)} refined nodes, {len(THEMES)} themes and {len(hash_names)} hash nodes '
          f'in {protocol["prepare_seconds"]:.1f}s', flush=True)


def matrix(main, out, rows, blocks):
    main_blocks = tuple(name for name in blocks if name in first.FINE)
    original = first.feature_matrix(main, rows, main_blocks)
    with np.load(out / 'design.npz', allow_pickle=False) as design:
        index = pd.Index(design['row_id']).get_indexer(rows.row_id)
        if (index < 0).any():
            raise ValueError('The refinement matrix and label IDs differ.')
        return np.column_stack([original, *(design[name][index] for name in blocks if name not in main_blocks)])


def checked_protocol(base, main, out):
    protocol = json.loads((out / 'protocol.json').read_text(encoding='utf-8'))
    if (protocol['source_hash'] != first.sha(Path(__file__))
            or protocol['arms'] != {key: list(value) for key, value in ARMS.items()}
            or protocol['design_hash'] != first.sha(out / 'design.npz')
            or protocol['transforms_hash'] != first.sha(out / 'feature_transforms.joblib')
            or protocol['labels_hash'] != first.sha(base / 'labels.parquet')):
        raise ValueError('A refinement input has changed since preparation.')
    if any(first.sha(main / name) != digest for name, digest in protocol['main_hash'].items()):
        raise ValueError('A frozen main study artifact has changed.')
    return first.sha(out / 'protocol.json')


def fit(base, main, out, arm):
    started = perf_counter()
    path = out / 'checkpoints' / f'{arm}.joblib'
    if path.exists() or (out / 'frozen_checkpoints.json').exists() or (main / 'metrics.csv').exists():
        raise FileExistsError('Refinement fit requires a new checkpoint and unscored studies.')
    protocol_hash = checked_protocol(base, main, out)
    rows = first.read_rows(base, ('train',), targets=True)
    train = rows.split.eq('train').to_numpy()
    values, scaler = first.standardize(matrix(main, out, rows, ARMS[arm]), train)
    fit_started = perf_counter()
    model = RandomForestClassifier(**first.CONFIG['forest'], random_state=SEED,
                                   n_jobs=first.CONFIG['threads']).fit(values, rows.delta)
    conditional = first.fit_conditional(values, rows, train)
    diagnostics = {'arm': arm, 'n_fit': len(rows), 'n_fit_positive': int(rows.delta.sum()),
                   'n_features': values.shape[1], 'fit_seconds': perf_counter() - fit_started,
                   'total_seconds': perf_counter() - started}
    if diagnostics['total_seconds'] > first.CONFIG['max_fit_seconds']:
        raise TimeoutError(f'{arm} exceeded the 1200 second arm limit.')
    path.parent.mkdir(exist_ok=True)
    joblib.dump({'model': model, 'conditional': conditional, 'learner': 'rf', 'calibration': None,
                 'preprocessing': scaler, 'diagnostics': diagnostics, 'protocol_sha256': protocol_hash},
                path, compress=3)
    print(f'Fit {arm} in {diagnostics["fit_seconds"]:.2f}s', flush=True)


def freeze(base, main, out):
    path = out / 'frozen_checkpoints.json'
    if path.exists() or (main / 'metrics.csv').exists():
        raise FileExistsError('Refinement freeze requires both studies unscored.')
    protocol_hash = checked_protocol(base, main, out)
    hashes = {}
    for arm in ARMS:
        checkpoint = out / 'checkpoints' / f'{arm}.joblib'
        bundle = joblib.load(checkpoint)
        if bundle['protocol_sha256'] != protocol_hash or bundle['diagnostics']['arm'] != arm:
            raise ValueError(f'Invalid checkpoint identity for {arm}.')
        hashes[arm] = first.sha(checkpoint)
    path.write_text(json.dumps({'frozen_at': datetime.now(timezone.utc).isoformat(),
                                'protocol_sha256': protocol_hash, 'checkpoints': hashes}, indent=2), encoding='utf-8')
    print(f'Froze {len(hashes)} refinement checkpoints', flush=True)


def paired_intervals(rows, forecasts):
    config = first.CONFIG['bootstrap']
    days = rows.date_pos.to_numpy() - int(rows.date_pos.min())
    n_days = int(days.max()) + 1
    block = config['block_days']
    n_reps = config['repetitions']
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, max(n_days - block + 1, 1), size=(n_reps, math.ceil(n_days / block)))
    sampled_days = (starts[..., None] + np.arange(block)).reshape(n_reps, -1)[:, :n_days]
    weights = np.vstack([np.ones(n_days), [np.bincount(sample, minlength=n_days) for sample in sampled_days]])
    results = {arm: first.metric_samples(rows, prediction, days, weights) for arm, prediction in forecasts.items()}
    for arm, control in CONTRASTS:
        for metric, values in results[arm].items():
            difference = values - results[control][metric]
            finite = difference[1:][np.isfinite(difference[1:])]
            if len(finite):
                conditional = metric.endswith('_mae') or metric.startswith('direction_')
                low, high = np.quantile(finite, [0.025, 0.975])
                yield {'arm': arm, 'control': control, 'metric': metric,
                       'n': int(rows.delta.sum()) if conditional else len(rows), 'delta': float(difference[0]),
                       'ci_95_low': float(low), 'ci_95_high': float(high), 'block_days': block,
                       'finite_reps': int(len(finite))}


def score(base, main, out):
    protocol_hash = checked_protocol(base, main, out)
    frozen = json.loads((out / 'frozen_checkpoints.json').read_text(encoding='utf-8'))
    if frozen['protocol_sha256'] != protocol_hash or set(frozen['checkpoints']) != set(ARMS):
        raise ValueError('Refinement checkpoint manifest is invalid.')
    if any(first.sha(out / 'checkpoints' / f'{arm}.joblib') != digest
           for arm, digest in frozen['checkpoints'].items()):
        raise ValueError('A refinement checkpoint has changed.')
    main_freeze = json.loads((main / 'frozen_checkpoints.json').read_text(encoding='utf-8'))
    baseline_path = main / 'checkpoints' / 'rf_fine.joblib'
    if first.sha(baseline_path) != main_freeze['checkpoints']['rf_fine']:
        raise ValueError('The main fine comparator changed after freeze.')
    rows = first.read_rows(base, ('validation', 'test'), targets=True)
    baseline = joblib.load(baseline_path)
    values, _ = first.standardize(first.feature_matrix(main, rows, baseline['blocks']), state=baseline['preprocessing'])
    forecasts = {'rf_fine': first.predict_arm(baseline, values)[0]}
    diagnostics = []
    for arm, blocks in ARMS.items():
        bundle = joblib.load(out / 'checkpoints' / f'{arm}.joblib')
        design = matrix(main, out, rows, blocks)
        values, _ = first.standardize(design, state=bundle['preprocessing'])
        forecasts[arm] = first.predict_arm(bundle, values)[0]
        diagnostics.append(bundle['diagnostics'])
    metrics, predictions, intervals = [], [], []
    for split in ('validation', 'test'):
        use = rows.split.eq(split).to_numpy()
        actual = rows.loc[use]
        selected = {name: values[use] for name, values in forecasts.items()}
        for arm in ARMS:
            estimates = selected[arm]
            metrics.append({'arm': arm, 'learner': 'rf', 'split': split, 'n': len(actual),
                            'n_positives': int(actual.delta.sum()), 'prevalence': float(actual.delta.mean()),
                            'mean_probability': float(estimates[:, 0].mean()), **score_predictions(actual, estimates)})
            frame = pd.DataFrame(estimates, columns=PRED_COLUMNS)
            frame.insert(0, 'row_id', actual.row_id.to_numpy())
            frame.insert(0, 'arm', arm)
            frame.insert(0, 'split', split)
            predictions.append(frame)
        intervals.extend({'split': split, **row} for row in paired_intervals(actual, selected))
    pd.DataFrame(metrics).to_csv(out / 'metrics.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(out / 'predictions.parquet', index=False)
    pd.DataFrame(intervals).to_csv(out / 'uncertainty.csv', index=False)
    (out / 'fit_diagnostics.json').write_text(json.dumps(diagnostics, indent=2), encoding='utf-8')
    print(f'Scored {len(ARMS)} refinement arms', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'fit', 'freeze', 'score'))
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--base', type=Path, default=first.BASE)
    parser.add_argument('--main', type=Path, default=first.OUT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--deadline', type=datetime.fromisoformat)
    args = parser.parse_args()
    if args.stage == 'fit' and args.arm is None:
        parser.error('fit requires --arm')
    if args.stage in ('prepare', 'fit') and (args.deadline is None or datetime.now(timezone.utc) >= args.deadline):
        parser.error('prepare and fit require the active research deadline')
    out = args.output or args.main / 'refinement'
    with threadpool_limits(limits=first.CONFIG['threads']):
        if args.stage == 'prepare':
            prepare(args.base, args.main, out)
        elif args.stage == 'fit':
            fit(args.base, args.main, out, args.arm)
        elif args.stage == 'freeze':
            freeze(args.base, args.main, out)
        else:
            score(args.base, args.main, out)


if __name__ == '__main__':
    main()
