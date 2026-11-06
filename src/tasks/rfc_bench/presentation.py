"""Build the local Task-1 and Task-2 presentation from saved item-level evidence, offline.

Run with ``python -m src.tasks.rfc_bench.presentation`` to write Marp Markdown,
final-result charts. Export the Markdown with Marp CLI to PPTX,
PDF or HTML. The analysis notebooks are the experiment entry points.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from src.tasks.rfc_bench import prompts, evaluate_detection, evaluate_diagnosis
from src.utils import paths


NAMES = {'E1': 'Zero-shot', 'E2': 'Verify', 'E3': 'Two examples',
         'E4': 'Three-way', 'E5': 'Verify + thinking', 'E6': 'Self-contrast'}
BLUE, ORANGE, GREY = '#0072B2', '#D55E00', '#6B7280'


def key(row):
    return row['pair_id'], row['side']


def metrics(rows):
    preds = [r.get('pred') for r in rows]
    return {'items': len(rows), **evaluate_detection.score(rows, preds),
            'per_category': evaluate_detection.by_category(rows, preds)}


def compare(reference, rows):
    valid = [r for r in rows if r.get('pred') in (0, 1)]
    anchor = [reference[key(r)] for r in valid]
    wins = sum(a['pred'] != a['label'] and b['pred'] == b['label'] for a, b in zip(anchor, valid))
    losses = sum(a['pred'] == a['label'] and b['pred'] != b['label'] for a, b in zip(anchor, valid))
    return {'e1_same_valid_items': metrics(anchor), 'variant_same_valid_items': metrics(valid),
            'wins': wins, 'losses': losses,
            'nominal_mcnemar_exact_p': float(binomtest(wins, wins + losses).pvalue)
            if wins + losses else 1.0}


def collect():
    """Verify the final candidate and concurrent controls on both frozen test sets."""
    result_file = paths.RUNS / 'summary.json'
    prediction_file = paths.RUNS / 'predictions.jsonl'
    pair_file = paths.DATA / 'cmin-pairs' / 'pairs.jsonl'
    confirmation_file = paths.DATA / 'cmin-pairs' / 'confirmation-261106.jsonl'
    audit = json.loads(result_file.read_text('utf-8'))
    rows = [json.loads(line) for line in prediction_file.read_text('utf-8').splitlines() if line.strip()]
    pairs = evaluate_detection.read_pairs(pair_file)
    confirmation = evaluate_detection.read_pairs(confirmation_file)
    if {p['ticker'] for p in pairs} & {p['ticker'] for p in confirmation}:
        raise ValueError('confirmation tickers overlap the original corpus')
    for name, file in (('heldout', pair_file), ('confirmation', confirmation_file)):
        expected_rows = evaluate_detection.load_items(file, None)
        if name == 'heldout':
            expected_rows = [r for r in expected_rows if not evaluate_detection.development_ticker(r['ticker'])]
        expected = {key(r): r for r in expected_rows}
        subset = [r for r in rows if r['evaluation_set'] == name]
        if len(subset) != len(expected) or {key(r) for r in subset} != set(expected):
            raise ValueError('final predictions do not cover the frozen test exactly once')
        for row in subset:
            if any(row[k] != expected[key(row)][k] for k in ('text', 'label', 'category', 'ticker')):
                raise ValueError('prediction identity differs from its evaluation data')
            probability = evaluate_detection.parse_semantic_score(row['raw'])
            predicted = int(probability >= audit['improvement']['threshold']) if probability is not None else None
            if probability != row['manipulation_score'] or predicted != row['pred']:
                raise ValueError('stored score or thresholded decision differs from the frozen rule')
        reference = [{**r, 'pred': r['reference_pred'], 'raw': r['reference_raw']} for r in subset]
        record = audit['improvement']['datasets'][name]
        if metrics(subset) != record['candidate'] or metrics(reference) != record['reference']:
            raise ValueError('stored final metrics differ from the retained predictions')
    audit['sources'] = [{'path': str(f), 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()}
                        for f in (result_file, prediction_file, pair_file, confirmation_file)]
    references = [{**r, 'pred': r['reference_pred'], 'raw': r['reference_raw']} for r in rows]
    return audit, pairs + confirmation, {'E1': references, 'E7': rows}


def charts(audit, out):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    datasets = audit['improvement']['datasets']
    labels = {'heldout': 'Held-out set', 'confirmation': 'Fresh confirmation'}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), layout='constrained')
    for ax, (name, result) in zip(axes, datasets.items()):
        values = [result['reference']['acc'], result['candidate']['acc'], audit['diagnosis']['datasets'][name]['acc']]
        ax.bar(['Task 1\nreference', 'Task 1\nfinal', 'Task 2\npaired'], values,
               color=['#9AA6B0', BLUE, ORANGE], width=.6)
        for i, value in enumerate(values):
            ax.text(i, value + .025, f'{value:.2%}', ha='center', fontsize=14)
        ax.set(ylim=(0, 1.12), ylabel='Accuracy', title=labels[name])
        ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'])
    fig.savefig(out / 'fig_task_comparison.svg'); fig.savefig(out / 'fig_task_comparison.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), layout='constrained')
    for ax, (name, result) in zip(axes, audit['diagnosis']['datasets'].items()):
        counts = np.array(result['confusion']['counts'])
        rates = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(rates, vmin=0, vmax=1, cmap='Blues')
        ax.set_xticks(range(5), ['Flipping', 'Numerical', 'Sentiment', 'Causal', 'Invalid'], fontsize=10)
        ax.set_yticks(range(4), ['Flipping', 'Numerical', 'Sentiment', 'Causal'], fontsize=11)
        ax.set(title=f"{labels[name]} · {result['pairs']} pairs", xlabel='Predicted type', ylabel='True type')
        for (i, j), value in np.ndenumerate(counts):
            ax.text(j, i, str(value), ha='center', va='center', fontsize=14,
                    color='white' if rates[i, j] > .5 else '#18232d')
    fig.savefig(out / 'fig_diagnosis_confusion.svg'); fig.savefig(out / 'fig_diagnosis_confusion.png', dpi=180)
    plt.close(fig)
    for name in ('fig_task_comparison.svg', 'fig_diagnosis_confusion.svg'):
        svg = out / name
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text('utf-8').splitlines()) + '\n', 'utf-8')


def table(headers, rows):
    return '<table><thead><tr>' + ''.join(f'<th>{html.escape(str(h))}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table>'


def highlight_changes(original: str, edited: str) -> tuple[str, str]:
    """Escape paragraph HTML and mark only changed tokens, preserving the text."""
    left, right = re.findall(r'\s+|\S+', original), re.findall(r'\s+|\S+', edited)
    outputs = [[], []]
    for tag, a, b, c, d in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        for side, tokens in enumerate((left[a:b], right[c:d])):
            text = html.escape(''.join(tokens))
            if tag != 'equal' and text.strip():
                kind = 'original' if side == 0 else 'edited'
                text = f'<mark class="{kind}">{text}</mark>'
            outputs[side].append(text)
    return ''.join(outputs[0]), ''.join(outputs[1])


def main():
    audit, _, predictions = collect()
    diagnosis, paired_predictions = evaluate_diagnosis.verify()
    audit['diagnosis'] = diagnosis
    datasets = audit['improvement']['datasets']
    out = paths.REPO / 'docs' / 'presentation'
    out.mkdir(parents=True, exist_ok=True)
    imgs = out / 'imgs'
    imgs.mkdir(exist_ok=True)
    charts(audit, imgs)
    slides = []

    def add(title, body, layout=''):
        slides.append(f'<div class="slide {layout}"><h1>{title}</h1>{body}</div>')

    case_id = 'cmin-flipping-6afcc9e8ed'
    case = {r['label']: r for r in predictions['E7'] if r['pair_id'] == case_id}
    paired_case = next(r for r in paired_predictions if r['pair_id'] == case_id)
    if set(case) != {0, 1}:
        raise ValueError('case study requires both retained predictions')
    original, edited = highlight_changes(case[0]['text'], case[1]['text'])
    excerpts = [re.split(r'(?<=[.!?])\s+', case[i]['text'], maxsplit=1)[0] for i in (0, 1)]
    _, short_edited = highlight_changes(*excerpts)
    score = round(case[1]['manipulation_score'] * 100)
    threshold = audit['improvement']['threshold']
    evidence = html.escape(re.split(r'(?<=[.!?])\s+', case[1]['raw'], maxsplit=1)[0])
    type_label = paired_case['pred'].upper() if paired_case['pred'] else 'INVALID'
    fresh = datasets['confirmation']['candidate']
    fresh_diagnosis = diagnosis['datasets']['confirmation']

    add('Same news.<br><span class="sun">Two different questions.</span>',
        '<div class="task-split"><div class="task-one"><div class="eyebrow">01 / DETECTION</div>'
        '<h2>Is it manipulated?</h2><p>One paragraph → a binary decision</p>'
        '<div class="output-line">SCORE: 0–100 <span>→</span> Original / Manipulated</div></div>'
        '<div class="task-two"><div class="eyebrow">02 / DIAGNOSIS</div>'
        '<h2>What kind of edit?</h2><p>Original + edited paragraph → an edit type</p>'
        '<div class="output-line">TYPE: <strong>Flipping · Numerical · Sentiment · Causal</strong></div></div></div>'
        '<p class="bottom-note">One model call per input · deepseek-chat → returned deepseek-flash · temperature 0<br>'
        'Local CMIN rule edits; the two tasks have different information and label spaces.</p>', 'dark opening')

    add('Task 1 <span class="muted">/</span> From evidence to a decision',
        '<div class="detect-grid"><div><div class="eyebrow blue">01 / INPUT</div><blockquote>' + short_edited +
        '</blockquote><p class="small">Excerpt from the full single-paragraph input.</p></div>'
        '<div><div class="eyebrow blue">02 / ONE MODEL CALL</div><div class="checks">'
        '<p><b>01</b> Direction &amp; actors</p><p><b>02</b> Numerical constraints</p>'
        '<p><b>03</b> Intensity &amp; certainty</p><p><b>04</b> Causal links</p></div></div>'
        '<div class="score-area"><div class="eyebrow blue">03 / PARSE &amp; DECIDE</div>'
        f'<div class="score-number">{score}<span>/100</span></div>'
        f'<div class="score-track"><i style="left:{100*threshold}%"></i><b style="left:{score}%"></b></div>'
        f'<div class="scale-labels"><span>0</span><span>Threshold {100*threshold:.0f}</span><span>100</span></div>'
        f'<p class="verdict">{score / 100:.2f} ≥ {threshold:.2f} <strong>→ Manipulated</strong></p></div></div>'
        f'<div class="evidence"><b>RECORDED EVIDENCE</b><p>{evidence}</p></div>'
        '<div class="highlight-strip"><strong>Fit once, then freeze.</strong> 638 development items / 7 tickers → best accuracy on grid 0.05–0.95 (step 0.05) → <b>τ = 0.20</b></div>'
        '<p class="caption">The original counterpart and test labels are withheld. The score reflects local evidence of an edit.</p>', 'detection')

    add('Task 2 <span class="muted">/</span> Read the change, name the edit',
        '<div class="diagnose-flow"><div class="word-pair"><div class="eyebrow orange">01 / SUPPLY BOTH TEXTS</div>'
        '<p><span>Original</span> stock <mark class="original">rose</mark> ~2.11%</p>'
        '<p><span>Edited</span> stock <mark class="edited">fell</mark> ~2.11%</p></div>'
        '<div class="big-arrow">→</div><div class="change"><div class="eyebrow orange">02 / ONE MODEL CALL</div>'
        '<h2>Direction <em>reverses.</em><br>Numbers stay fixed.</h2></div>'
        '<div class="big-arrow">→</div><div class="type-result"><div class="eyebrow orange">03 / PARSE TYPE</div>'
        f'<strong>{type_label}</strong><p>One of four categories</p></div></div>'
        '<div class="category-grid"><div class="chosen"><b>FLIPPING</b><span>Reverse direction, polarity, actor/action or the central claim.</span></div>'
        '<div><b>NUMERICAL</b><span>Change quantities, percentages or numerical magnitude.</span></div>'
        '<div><b>SENTIMENT</b><span>Change intensity or certainty; retain the direction.</span></div>'
        '<div><b>CAUSAL</b><span>Change a causal, concessive or temporal relationship.</span></div></div>'
        '<p class="caption">Excerpts shown; the full pair goes to the model. Fixed definitions, no tuning or demonstrations.<br>'
        'The edited version is identified in advance; gold category, pair ID and generator rules are withheld.</p>', 'diagnosis')

    columns = []
    for label, title, paragraph in ((0, 'ORIGINAL', original), (1, 'EDITED', edited)):
        row = case[label]
        decision = 'Original' if row['pred'] == 0 else 'Manipulated'
        for price in ('$68.37', '$69.81'):
            paragraph = paragraph.replace(price, f'<span class="price">{price}</span>')
        columns.append(f'<div class="text-sample sample-{label}"><div class="eyebrow">{title}</div>'
                       f'<blockquote>{paragraph}</blockquote><div class="sample-result">'
                       f'<span>Task 1 · SCORE {round(row["manipulation_score"] * 100)}</span><b>{decision}</b></div></div>')
    add('One word reverses the claim.',
        '<div class="case-columns">' + ''.join(columns) + '</div>'
        '<div class="case-conclusion"><div><span class="eyebrow">PRICE EVIDENCE</span>'
        '<p>$68.37 <span class="blue">→</span> $69.81 <b class="blue">+2.11%</b></p></div>'
        f'<div><span class="eyebrow orange">TASK 2 · BOTH PARAGRAPHS</span><p class="orange">TYPE: {type_label}</p></div></div>'
        '<p class="caption">Full saved Merck test inputs and recorded outputs. Task 1 saw each paragraph separately; Task 2 saw the pair.</p>', 'case-study')

    rows = []
    for name, result in datasets.items():
        label = 'Held-out' if name == 'heldout' else 'Fresh'
        for task, count, metric, interval in (
            ('Task 1', result['candidate']['items'], result['candidate'], result['ticker_bootstrap']['accuracy_95_ci']),
            ('Task 2', diagnosis['datasets'][name]['pairs'], diagnosis['datasets'][name], diagnosis['datasets'][name]['ticker_bootstrap']['accuracy_95_ci'])):
            rows.append([label + ' · ' + task, count, f"{metric['acc']:.2%}", f"{metric['macro_f1']:.4f}",
                         metric['invalid'], '–'.join(f'{v:.2%}' for v in interval)])
    add('Final results <span class="muted">/</span> Fresh confirmation',
        '<div class="result-heroes"><div><div class="eyebrow">TASK 1 · SINGLE PARAGRAPH</div>'
        f'<strong class="ice">{fresh["acc"]:.2%}</strong><span>800 paragraph decisions</span></div>'
        '<div><div class="eyebrow">TASK 2 · ORIGINAL + EDIT</div>'
        f'<strong class="peach">{fresh_diagnosis["acc"]:.2%}</strong><span>400 paired decisions</span></div></div>'
        '<div class="metrics">' + table(['Set / task', 'N', 'Accuracy', 'Macro-F1', 'Invalid', '95% accuracy CI'], rows) + '</div>'
        '<p class="bottom-note">Held-out: 34 tickers · Fresh: 62 previously unused tickers · 95% intervals: 5,000 ticker-cluster resamples.<br>'
        'All planned inputs retained; Task-1 overall and length-matched accuracy are identical.</p>', 'dark results')

    add('Providing a reference changes the task.',
        '<img class="plot" src="imgs/fig_task_comparison.svg" alt="Task-1 reference and final detector alongside paired Task-2 accuracy" />'
        '<div class="gain-strip"><span>Task-1 gain over its reference</span>'
        f'<b>Held-out {100*datasets["heldout"]["gain"]:+.2f} pp</b>'
        f'<b>Fresh {100*datasets["confirmation"]["gain"]:+.2f} pp</b></div>'
        '<p class="caption"><strong>Different information, different labels.</strong> Task 2 receives the original and predicts four edit types; its higher score is not a same-task improvement.</p>', 'comparison')

    add('Task 2 <span class="muted">/</span> The remaining errors',
        '<img class="plot confusion" src="imgs/fig_diagnosis_confusion.svg" alt="Task-2 category confusion for held-out and fresh-confirmation pairs" />'
        '<div class="error-strip">' + ''.join(
            f'<div><b>{r["pairs"]-r["correct"]}</b><span>errors / {r["pairs"]} pairs<br>{"Held-out" if name == "heldout" else "Fresh confirmation"}</span></div>'
            for name, r in diagnosis['datasets'].items()) +
        f'<div><b>{sum(r["invalid"] for r in diagnosis["datasets"].values())}</b><span>invalid<br>responses</span></div></div>'
        '<p class="caption">Cells show counts; shading is normalized by true category. Paired diagnosis can recognize rule-built edit patterns.<br>'
        'Expert edit validation and independent factual verification remain outside this study.</p>', 'confusion-slide')

    css = '''section{display:block!important;padding:42px 52px!important;background:#fff;color:#102a43;font-family:Arial,sans-serif;font-size:24px}
section:has(.dark){background:#102a43;color:#f5f9fc}section:has(.diagnosis){background:#faf7f1}
section h1{font-size:38px!important;font-weight:700;line-height:1.12!important;margin:0 0 28px!important;color:inherit!important;letter-spacing:-1px}
section h2{font-size:28px;line-height:1.25;margin:15px 0;color:inherit}
section p{line-height:1.4;margin:12px 0}.muted{color:#8ba1b4}.blue{color:#0072b2}.orange{color:#c25219}.sun{color:#ffe086}.ice{color:#70d4ff}.peach{color:#ffb476}
.eyebrow{font-size:15px;font-weight:700;letter-spacing:1.7px;line-height:1.3}.caption,.bottom-note{font-size:16px!important;line-height:1.45!important;color:#526575;margin:18px 0 0!important}
.dark .bottom-note{color:#bdcedd}.dark h1 .muted{color:#88a1b8}section .dark h1{font-size:40px!important}
footer,section::after{font-size:12px;color:#71859a}section:has(.dark) footer,section:has(.dark)::after{color:#a4b9cb}
section .opening h1{font-size:56px!important}.task-split{display:grid;grid-template-columns:1fr 1fr;gap:50px;margin:38px 0 28px}.task-split>div{padding-top:20px;border-top:5px solid #70d4ff}.task-split .task-two{border-color:#ffb476}
.task-one .eyebrow{color:#70d4ff}.task-two .eyebrow{color:#ffb476}.task-split h2{font-size:35px}.task-split p{font-size:22px;color:#deebf4}.output-line{font-size:20px;line-height:1.6;margin-top:24px}.output-line span{color:#ffe086;padding:0 8px}.output-line strong{color:#ffb476;font-weight:400}
.detect-grid{display:grid;grid-template-columns:1.1fr 1fr 1fr;gap:35px;margin:28px 0 20px}.detect-grid>div{min-width:0}.detect-grid blockquote{font-size:24px;line-height:1.4;margin:20px 0 12px;padding:0;border:0;color:#102a43}.small{font-size:15px;color:#64788a}
.checks{margin-top:20px}.checks p{font-size:21px;margin:0;padding:8px 0;border-bottom:1px solid #dce5ec}.checks b{font-size:16px;color:#0072b2;margin-right:12px}.score-area{border-left:1px solid #d4e0e9;padding-left:28px}.score-number{font-size:94px;font-weight:700;color:#0072b2;line-height:1.1;margin-top:13px}.score-number span{font-size:25px;font-weight:400;color:#7a8e9f}
.score-track{height:10px;background:linear-gradient(to right,#daeaf3 0%,#daeaf3 20%,#0072b2 20%,#0072b2 100%);position:relative;margin-top:22px}.score-track i{position:absolute;top:-6px;height:23px;border-left:3px solid #102a43}.score-track b{position:absolute;top:-7px;height:24px;border-left:4px solid #d55e00}.scale-labels{position:relative;height:18px;font-size:13px;margin-top:12px;color:#526575}.scale-labels span{position:absolute;top:0}.scale-labels span:first-child{left:0}.scale-labels span:nth-child(2){left:20%;transform:translateX(-50%)}.scale-labels span:last-child{right:0}.verdict{font-size:19px}.verdict strong{display:block;font-size:25px;color:#0072b2}
.evidence{border-left:5px solid #0072b2;padding:12px 18px;background:#eef6fb}.evidence>b{font-size:13px;letter-spacing:1.2px;color:#0072b2}.evidence p{font-size:18px;line-height:1.4;margin:7px 0 0}.highlight-strip{background:#fff0bc;padding:13px 16px;font-size:18px;line-height:1.4;margin-top:15px}
.diagnose-flow{display:grid;grid-template-columns:1.4fr 38px 1.2fr 38px 1fr;gap:16px;align-items:center;margin:35px 0 30px}.word-pair p{font-size:23px;margin:19px 0}.word-pair p>span{display:block;font-size:14px;color:#64788a;margin-bottom:5px}.big-arrow{font-size:38px;color:#c25219}.change h2{font-size:27px;font-weight:400;line-height:1.5}.change em{font-style:normal;font-weight:700;color:#c25219}.type-result strong{display:block;font-size:35px;color:#c25219;margin-top:25px}.type-result p{font-size:17px}
.category-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px 30px}.category-grid>div{display:grid;grid-template-columns:135px 1fr;gap:14px;padding:16px 13px;border-top:2px solid #d7dfe5;font-size:18px;line-height:1.35}.category-grid b{font-size:15px;letter-spacing:.5px}.category-grid .chosen{background:#ffe3c1;border-top-color:#c25219;color:#963c0d}
mark{font-weight:700;padding:1px 6px;color:#102a43}mark.original{background:#c5edf8;border-bottom:3px solid #0072b2}mark.edited{background:#ffd58a;border-bottom:3px solid #c25219}.price{font-weight:700;color:#0072b2;text-decoration:underline;text-decoration-thickness:2px;text-underline-offset:3px}
.case-columns{display:grid;grid-template-columns:1fr 1fr;gap:34px}.text-sample{padding:20px 22px;background:#f3f7fa;border-top:5px solid #0072b2}.text-sample.sample-1{background:#fff6e9;border-color:#c25219}.text-sample blockquote{font-size:23px;line-height:1.45;margin:19px 0;padding:0;border:0;color:#354e63}.sample-result{border-top:1px solid #cbd9e3;padding-top:15px;font-size:18px;display:flex;justify-content:space-between;gap:10px}.sample-result b{color:#0072b2}.sample-1 .sample-result b{color:#c25219}
.case-conclusion{display:grid;grid-template-columns:1.2fr 1fr;gap:45px;margin-top:28px}.case-conclusion p{font-size:29px;font-weight:700;margin:9px 0}.case-conclusion b{margin-left:18px}
.result-heroes{display:grid;grid-template-columns:1fr 1fr;gap:50px;margin:22px 0 25px}.result-heroes>div{border-top:2px solid #456078;padding-top:14px}.result-heroes strong{display:block;font-size:76px;line-height:1.15;margin:10px 0 3px}.result-heroes span{font-size:18px;color:#bdcedd}
section .metrics table{display:table;width:100%;border-collapse:collapse;font-size:19px;margin:0!important;background:transparent!important}.metrics thead,.metrics tbody,.metrics tr{background:transparent!important}.metrics th,.metrics td{border:0!important;border-bottom:1px solid #39536b!important;padding:10px 11px!important;color:#f5f9fc;text-align:left}.metrics th{color:#bdcedd;font-size:16px}.metrics tbody tr:nth-child(odd) td:nth-child(3){color:#70d4ff;font-weight:700}.metrics tbody tr:nth-child(even) td:nth-child(3){color:#ffb476;font-weight:700}
section img.plot{width:100%;height:420px;object-fit:contain;display:block}section img.confusion{height:385px}.gain-strip{display:flex;justify-content:space-between;align-items:center;background:#eef6fb;border-left:5px solid #0072b2;padding:14px 18px;font-size:20px}.gain-strip b{color:#0072b2;font-size:24px}
.error-strip{display:flex;justify-content:space-around;background:#102a43;color:#f5f9fc;padding:14px 20px}.error-strip>div{display:flex;gap:18px;align-items:center}.error-strip b{font-size:46px;color:#ffb476}.error-strip>div:last-child b{color:#70d4ff}.error-strip span{font-size:17px;line-height:1.4}
'''
    frontmatter = ('---\nmarp: true\ntheme: default\nsize: 16:9\npaginate: true\n'
                   'title: Financial news manipulation — detection and comparative diagnosis\n'
                   'footer: "CS277 · CMIN rule-built edits · 6 November 2026"\nstyle: |\n' +
                   '\n'.join('  ' + line for line in css.splitlines()) + '\n---\n\n')
    (out / 'RFC-BENCH_26-11-06.md').write_text(frontmatter + '\n\n---\n\n'.join(slides) + '\n', 'utf-8')
    print(f'Wrote {len(slides)} verified Marp slides for both tasks to {out}')


if __name__ == '__main__':
    main()
