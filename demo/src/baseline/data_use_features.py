"""Cutoff-aligned headline features and train-fitted subtypes for the frozen event panel."""

import re
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from demo.src.baseline.graph_prediction_experiment import LAG_BINS, SEED, SPLITS, split_at


TEXT_COMPONENTS = 20
MIN_TITLE_SUPPORT = 200
UNTYPED_TOPICS = 16
EVENT_COLUMNS = [
    'ticker', 'anchor_date', 'ts_utc', 'title', 'canonical_id', 'event_code',
    'confidence', 'scope', 'is_strong', 'magnitude_pct', 'magnitude_usd_bn',
]
CUES = {
    'positive_wording': r'\b(?:beats?|surges?|rall(?:y|ies)|gains?|rises?|upgrades?|growth|higher)\b',
    'negative_wording': r'\b(?:miss(?:es|ed)?|slumps?|drops?|falls?|downgrades?|loss(?:es)?|lower)\b',
    'preview_wording': r'\b(?:preview|ahead of|what to expect|expected to|forecast|outlook)\b',
    'speculative_wording': r'\b(?:rumou?rs?|reportedly|in talks|considering|could|might|may)\b',
    'announced_wording': r'\b(?:announc(?:es|ed)|agre(?:es|ed)|sign(?:s|ed)|confirms?)\b',
    'completed_wording': r'\b(?:complet(?:es|ed)|clos(?:es|ed) the|finaliz(?:es|ed))\b',
}


def causal_event_rows(events, calendar, tickers):
    """Apply the frozen causal_news selection before reading any headline features."""
    anchors = pd.DatetimeIndex(events['anchor_date'])
    cutoff = (anchors + pd.Timedelta(hours=9, minutes=30)).tz_localize('America/New_York')
    timestamps = pd.DatetimeIndex(pd.to_datetime(events['ts_utc'], utc=True))
    date_pos = calendar.get_indexer(anchors)
    owner_pos = pd.Index(tickers).get_indexer(events['ticker'])
    if (date_pos < 0).any() or (owner_pos < 0).any():
        raise ValueError('Event ticker or anchor is outside the frozen panel.')

    splits = split_at(anchors)
    available = timestamps < cutoff
    selected = events.loc[available].copy()
    selected['date_pos'] = date_pos[available]
    selected['news_stock_pos'] = owner_pos[available]
    selected['split'] = splits[available]
    selected['log_minutes_before_cutoff'] = np.log1p(
        (cutoff[available] - timestamps[available]).total_seconds() / 60
    )
    selected['normalized_title'] = (selected['title'].fillna('').str.lower()
                                    .str.replace(r'[^a-z0-9]+', ' ', regex=True).str.strip())
    first_anchor = selected.groupby('normalized_title', sort=False)['anchor_date'].transform('min')
    named = selected['normalized_title'].ne('')
    repeated = (split_at(first_anchor) != selected['split']) & named
    selected['title_age_days'] = (selected['anchor_date'] - first_anchor).dt.days.where(named, 0)
    audit = {}
    for split in SPLITS:
        in_split = selected['split'].eq(split)
        audit[split] = {
            'heads_after_upstream_owner_dedup': int((splits == split).sum()),
            'heads_after_cutoff_rejected': int(((splits == split) & ~available).sum()),
            'heads_from_earlier_split_rejected': int((in_split & repeated).sum()),
            'heads_retained': int((in_split & ~repeated).sum()),
        }
    return selected.loc[~repeated].reset_index(drop=True), audit


def _fit_title_topics(events, codes):
    title_ids, titles = pd.factorize(events['normalized_title'], sort=False)
    train = events['split'].eq('train').to_numpy()
    titled = events['normalized_title'].ne('').to_numpy()
    train_ids = np.unique(title_ids[train & titled])
    title_strings = titles.to_numpy()
    vectorizer = TfidfVectorizer(
        dtype=np.float32, min_df=10, max_features=16_000, ngram_range=(1, 2),
        lowercase=False, stop_words='english', sublinear_tf=True,
    )
    train_terms = vectorizer.fit_transform(title_strings[train_ids])
    svd = TruncatedSVD(n_components=TEXT_COMPONENTS, random_state=SEED)
    svd.fit(train_terms)
    terms = vectorizer.transform(title_strings)
    embeddings = svd.transform(terms).astype(np.float32)
    known = np.asarray(terms.getnnz(axis=1) > 0).ravel()
    lengths = np.linalg.norm(embeddings, axis=1)
    normalized = embeddings / np.maximum(lengths[:, None], 1e-12)

    event_codes = events['event_code'].to_numpy()
    ticker_days = events[['news_stock_pos', 'date_pos']].to_numpy()
    original_titles = events['title'].fillna('').to_numpy()
    assignments = np.full(len(events), -1, dtype=np.int16)
    names, models, summaries = [], {}, {}
    train_words = vectorizer.get_feature_names_out()
    for parent in (*codes, 'Z0'):
        per_parent = np.flatnonzero(event_codes == parent)
        parent_ids = np.unique(title_ids[per_parent[train[per_parent]]])
        usable_ids = parent_ids[known[parent_ids]]
        cluster_count = UNTYPED_TOPICS if parent == 'Z0' else 2
        member = np.full(len(per_parent), -1, dtype=np.int16)
        clusterer, kept = None, np.array([], dtype=int)
        support = np.zeros(cluster_count, dtype=int)
        if len(usable_ids) >= MIN_TITLE_SUPPORT * cluster_count:
            clusterer = MiniBatchKMeans(
                n_clusters=cluster_count, batch_size=2048, n_init=1, max_iter=35, random_state=SEED,
            ).fit(normalized[usable_ids])
            support = np.bincount(clusterer.labels_, minlength=cluster_count)
            kept = np.flatnonzero(support >= MIN_TITLE_SUPPORT)
            if parent != 'Z0' and len(kept) != cluster_count:
                kept = np.array([], dtype=int)
        has_terms = known[title_ids[per_parent]]
        default_topic = -1
        if len(kept):
            member[has_terms] = clusterer.predict(normalized[title_ids[per_parent[has_terms]]])
            if parent != 'Z0':
                # A typed out-of-vocabulary title still identifies its coarse parent.
                default_topic = int(kept[support[kept].argmax()])
                member[~has_terms] = default_topic

        names_and_members = [(f'{parent}_topic_{cluster:02d}', member == cluster) for cluster in kept]
        if parent == 'Z0' or not len(kept):
            fallback = 'Z0_rare_or_unassigned' if parent == 'Z0' else f'{parent}_fallback'
            names_and_members.append((fallback, ~np.isin(member, kept)))
        topics = []
        for name, selected in names_and_members:
            assignments[per_parent[selected]] = len(names)
            names.append(name)
            selected_train = per_parent[train[per_parent] & selected]
            title_rows = selected_train[titled[selected_train]]
            distinct_titles, first = np.unique(title_ids[title_rows], return_index=True)
            representative = first[:3]
            if len(topics) < len(kept):
                center = clusterer.cluster_centers_[kept[len(topics)]]
                scores = normalized[distinct_titles] @ center
                representative = first[np.argsort(-scores, kind='stable')[:3]]
            topics.append({
                'code': name, 'train_unique_titles': int(len(distinct_titles)),
                'train_headlines': int(len(selected_train)),
                'train_ticker_days': int(len(np.unique(ticker_days[selected_train], axis=0))),
                'example_train_headlines': original_titles[title_rows[representative]].tolist(),
            })
        if len(kept):
            weights = clusterer.cluster_centers_[kept] @ svd.components_
            for topic, row in zip(topics, weights):
                topic['top_lexical_terms'] = train_words[np.argsort(row)[-6:][::-1]].tolist()
        models[parent] = {'clusterer': clusterer if len(kept) else None, 'kept_topics': kept,
                          'out_of_vocabulary_default_topic': default_topic}
        summaries[parent] = {
            'train_unique_titles_with_terms': int(len(usable_ids)),
            'train_cluster_support_before_pooling': support.tolist(),
            'retained': topics,
        }
    if (assignments < 0).any():
        raise ValueError('Event code is outside the declared taxonomy.')

    state = {'vectorizer': vectorizer, 'svd': svd, 'parents': models, 'fine_codes': names}
    audit = {'training_unique_titles': int(len(train_ids)), 'vocabulary': int(len(train_words)),
             'text_components': int(embeddings.shape[1]),
             'train_minimum_unique_titles_per_topic': MIN_TITLE_SUPPORT,
             'text_explained_variance': float(svd.explained_variance_ratio_.sum()), 'parents': summaries}
    return embeddings[title_ids], known[title_ids], assignments, np.asarray(names), state, audit


def _observable_day_features(events, day_id, day_count):
    """Headline-derived values present before the opening cutoff."""
    titles = events['title'].fillna('')
    owner_signal = np.zeros(len(events), dtype=bool)
    for ticker, positions in events.groupby('ticker', sort=False).indices.items():
        symbol = re.escape(ticker)
        bare = rf'|(?<!\w){symbol}(?!\w)' if len(ticker) >= 3 else ''
        owner_signal[positions] = titles.iloc[positions].str.contains(rf'\${symbol}(?!\w){bare}').to_numpy()
    attrs = {
        'confidence': events['confidence'].fillna(0).to_numpy(),
        'scope_sector': events['scope'].eq('sector').to_numpy(),
        'scope_market': events['scope'].eq('market').to_numpy(),
        'strong_headline': events['is_strong'].fillna(False).to_numpy(),
        'explicit_owner_symbol': owner_signal,
        'previously_seen_title': events['title_age_days'].gt(0).to_numpy(),
        'log_title_age_days': np.log1p(events['title_age_days'].to_numpy()),
        'log_minutes_before_cutoff': events['log_minutes_before_cutoff'].to_numpy(),
    }
    attrs.update({name: titles.str.contains(pattern, case=False).to_numpy()
                  for name, pattern in CUES.items()})
    for column in ('magnitude_pct', 'magnitude_usd_bn'):
        values = events[column].to_numpy(dtype=float, na_value=np.nan)
        has_value = np.isfinite(values)
        attrs[f'{column}_present'] = has_value
        attrs[f'log_{column}'] = np.log1p(np.where(has_value, np.abs(values), 0))
    sums = np.column_stack([np.bincount(day_id, weights=values, minlength=day_count)
                            for values in attrs.values()]).astype(np.float32)
    return sums, list(attrs)


def _window_means(daily, weight, day_windows):
    means = []
    for window in day_windows:
        denominator = np.maximum(weight[window].sum(axis=1), 1)
        means.append(daily[window].sum(axis=1) / denominator[:, None])
    return np.column_stack(means).astype(np.float32)


def build_data_use_features(base: Path, rows: pd.DataFrame):
    """Build aligned semantic, continuous-text and fine-type blocks without outcomes."""
    started = perf_counter()
    with np.load(base / 'full_panel.npz') as panel:
        calendar = pd.DatetimeIndex(panel['calendar'].astype('datetime64[ns]'))
        tickers = panel['tickers']
        codes = panel['codes'].tolist()
    events = pd.read_parquet(base / 'events.parquet', columns=EVENT_COLUMNS)
    events, news_audit = causal_event_rows(events, calendar, tickers)
    row_owner = pd.Index(tickers).get_indexer(rows['ticker'])
    row_date = calendar.get_indexer(rows['anchor_date'])
    if not rows['row_id'].is_unique or (row_date < 0).any() or (row_owner < 0).any():
        raise ValueError('Invalid frozen row IDs, owners or anchor dates.')
    np.testing.assert_array_equal(row_owner, rows['news_stock_pos'])
    np.testing.assert_array_equal(row_date, rows['date_pos'])
    np.testing.assert_array_equal(split_at(rows['anchor_date']), rows['split'])

    with threadpool_limits(limits=4):
        text, known, fine_ids, fine_codes, state, topic_audit = _fit_title_topics(events, codes)
    day_count = len(tickers) * len(calendar)
    day_id = events['news_stock_pos'].to_numpy() * len(calendar) + events['date_pos'].to_numpy()
    row_day = row_owner * len(calendar) + row_date
    daily_count = np.bincount(day_id, minlength=day_count + 1)
    if (daily_count[row_day] == 0).any():
        raise ValueError('A frozen feature row has no cutoff-eligible retained headline.')
    lag = np.arange(LAG_BINS[-1][-1] + 1)
    day_lags = np.where(row_date[:, None] >= lag, row_day[:, None] - lag, day_count)
    windows = [day_lags[:, :1], *(day_lags[:, first:last + 1] for first, last in LAG_BINS)]
    window_names = ['current', *(f'lag_{first}_{last}' for first, last in LAG_BINS)]

    semantic_sums, semantic_names = _observable_day_features(events, day_id, day_count + 1)
    semantic = _window_means(semantic_sums, daily_count, windows)
    typed_count = np.bincount(day_id[events['event_code'].ne('Z0')], minlength=day_count + 1)
    semantic = np.column_stack([semantic, typed_count[row_day] / daily_count[row_day]]).astype(np.float32)
    text_sums = np.zeros((day_count + 1, text.shape[1]), dtype=np.float32)
    np.add.at(text_sums, day_id, text)
    known_count = np.bincount(day_id[known], minlength=day_count + 1)
    text_features = _window_means(text_sums, known_count, windows)
    text_coverage = known_count[row_day] / daily_count[row_day]
    text_features = np.column_stack([text_features, text_coverage]).astype(np.float32)

    n_codes = len(fine_codes)
    fine_daily = np.bincount(day_id * n_codes + fine_ids, minlength=(day_count + 1) * n_codes)
    fine_daily = fine_daily.reshape(day_count + 1, n_codes)
    current = (fine_daily[row_day] > 0).astype(np.float32)
    history = np.stack([(fine_daily[window] > 0).mean(axis=1, dtype=np.float32)
                        for window in windows[1:]], axis=2)
    fine = np.column_stack([np.log1p(fine_daily[row_day]), *history.transpose(2, 0, 1)]).astype(np.float32)
    feature_names = {
        'semantic': [f'{window}_{attr}' for window in window_names for attr in semantic_names] + ['typed_title_fraction'],
        'text': [f'{window}_title_svd_{i:02d}' for window in window_names for i in range(text.shape[1])] + ['current_title_vocabulary_fraction'],
        'fine': [f'{window}_{code}' for window in window_names for code in fine_codes],
    }
    is_topic = np.asarray(['_topic_' in code for code in fine_codes])
    has_topic = known & is_topic[fine_ids]
    per_split = {}
    for split in SPLITS:
        included = events['split'].eq(split).to_numpy()
        per_split[split] = {
            'vocabulary_coverage': float(known[included].mean()) if included.any() else None,
            'headlines_assigned_to_supported_subtopic': int((has_topic & included).sum()),
            'untyped_headlines_assigned_to_supported_subtopic': int(
                (has_topic & included & events['event_code'].eq('Z0')).sum()),
        }
    audit = {'news': news_audit, 'topics': topic_audit, 'fine_node_count': int(n_codes),
             'per_split': per_split, 'seconds': perf_counter() - started}
    return {'blocks': {'semantic': semantic, 'text': text_features, 'fine': fine},
            'feature_names': feature_names, 'current': current, 'history': history,
            'fine_codes': fine_codes, 'audit': audit, 'state': state}
