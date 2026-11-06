"""Build the local Task-1 presentation from saved item-level evidence, offline.

Run with ``python -m src.tasks.rfc_bench.presentation`` to write Marp Markdown,
charts, notes and verified metrics. Export the Markdown with Marp CLI to PPTX,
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

from src.tasks.rfc_bench import prompts, evaluate_detection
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
    fig, ax = plt.subplots(figsize=(11.6, 4.0), layout='constrained')
    values = [audit['ladder'][v]['acc'] for v in NAMES]
    ax.bar(list(NAMES), values, color=[BLUE if v == 'E1' else ORANGE if v == 'E5' else '#8CBBD5' for v in NAMES], width=.55)
    for i, v in enumerate(values):
        ax.text(i, .70 if i in (0, 4) else v + .018, f'{v:.2%}', ha='center', fontsize=13)
    ax.axhline(.5, color=GREY, linestyle=':', label='Balanced chance: 50%')
    ax.axhline(audit['ladder']['E1']['acc'] + .04, color=ORANGE, linestyle='--', label='Promotion margin: 67%')
    ax.set(ylim=(0, .85), ylabel='Accuracy', xlabel='Same 400 items; 0 invalid in each run')
    ax.set_yticks(np.arange(0, .81, .2), [f'{v:.0%}' for v in np.arange(0, .81, .2)])
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.16), ncol=2, frameon=False)
    fig.savefig(out / 'fig_ladder.svg'); fig.savefig(out / 'fig_ladder.png', dpi=180)
    plt.close(fig)
    cats = ['flipping', 'numerical', 'sentiment', 'causal']
    fig, ax = plt.subplots(figsize=(7.0, 4.5), layout='constrained')
    x = np.arange(4)
    for offset, title, values, color in [
        (-.18, 'E1 zero-shot', [audit['e1_full']['per_category'][c] for c in cats], BLUE),
        (.18, 'Lexical TF-IDF (OOF)', [audit['probes']['1600']['results']['lexical TF-IDF']['per_category'][c] for c in cats], ORANGE)]:
        ax.bar(x + offset, values, .34, label=title, color=color)
        for xi, value in zip(x + offset, values):
            ax.text(xi, value + .025, f'{value:.1%}', ha='center', fontsize=11)
    ax.set(ylim=(0, 1.1), ylabel='Accuracy', xlabel='400 items per category; 1,600 total')
    ax.set_xticks(x, [c.title() for c in cats])
    ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'])
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.15), ncol=2, frameon=False, fontsize=11)
    fig.savefig(out / 'fig_categories.svg'); fig.savefig(out / 'fig_categories.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), layout='constrained')
    for ax, (name, result) in zip(axes, audit['improvement']['datasets'].items()):
        values = [result['reference']['acc'], result['uncalibrated']['acc'], result['candidate']['acc']]
        ax.bar(['Original', 'Semantic\n0.50', 'Calibrated\n0.20'], values,
               color=[BLUE, '#8CBBD5', ORANGE], width=.6)
        for i, value in enumerate(values):
            ax.text(i, value + .025, f'{value:.2%}', ha='center', fontsize=11)
        ax.axhline(.65, color=GREY, linestyle='--', linewidth=1, label='Strong bar: 65%')
        ax.set(ylim=(0, 1), ylabel='Accuracy', title=f"{name.title()}: {result['candidate']['items']} items")
        ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'])
        ax.legend(loc='upper left', frameon=False, fontsize=10)
    fig.savefig(out / 'fig_improvement.svg'); fig.savefig(out / 'fig_improvement.png', dpi=180)
    plt.close(fig)
    for name in ('fig_ladder.svg', 'fig_categories.svg', 'fig_improvement.svg'):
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
    audit, pairs, predictions = collect()
    improvement = audit['improvement']
    report = ['# Calibrated semantic detection — 6 November 2026', '',
              '**Retained candidate: local semantic checks with a development-fitted threshold of 0.20.**', '',
              'The prompt and threshold were frozen before evaluating either test set. The candidate receives only one paragraph. E1 was rerun concurrently on identical inputs.', '',
              '| Evaluation set | Items | E1 reference | Semantic checks, 0.50 | Calibrated, 0.20 | Gain (pp) |',
              '|---|---:|---:|---:|---:|---:|']
    for name, result in improvement['datasets'].items():
        report.append(f"| {name} | {result['candidate']['items']} | {result['reference']['acc']:.2%} | {result['uncalibrated']['acc']:.2%} | **{result['candidate']['acc']:.2%}** | {100*result['gain']:+.2f} |")
    report += ['', '## What changed', '',
               'The old detector accepted 89.25% of originals but detected only 37.25% of edited paragraphs. The new prompt examines direction, numerical constraints, intensity/grammar and causal links before emitting a score. Its threshold is fitted on 638 development items from seven tickers, never on either test set. Development accuracy rose from 61.29% (old E1) to 64.89% (semantic checks at 0.50) to 67.24% (threshold 0.20).', '',
               '## Acceptance and limits', '']
    for name, result in improvement['datasets'].items():
        report += [f"- {name}: strong 65% score criterion {'met' if result['strong_pass'] else 'not met'}; strict +4-point/all-category promotion rule {'met' if result['promotion_pass'] else 'not met'}. Invalid responses: {result['candidate']['invalid']}."]
    report += ['', '| Category | Historical held-out E1 | Held-out candidate | Fresh E1 | Fresh candidate |', '|---|---:|---:|---:|---:|']
    for category in ('flipping', 'numerical', 'sentiment', 'causal'):
        old = improvement['datasets']['heldout']; fresh = improvement['datasets']['confirmation']
        report += [f"| {category.title()} | {old['reference']['per_category'][category]:.2%} | {old['candidate']['per_category'][category]:.2%} | {fresh['reference']['per_category'][category]:.2%} | {fresh['candidate']['per_category'][category]:.2%} |"]
    report += ['', 'The historical set had already been inspected in previous work; the fresh confirmation contains 400 pairs from 62 unused tickers and was constructed once using unchanged rules. Both results remain visible. Numerical edits without internal evidence can be unidentifiable. These are rule-built edits, not independently verified misinformation; the calibrated detector uses labeled development data and is not zero-shot.', '',
               '`predictions.jsonl` contains final test decisions, scores and concurrent E1 controls. `summary.json` contains the frozen protocol, aggregate development evidence, both test summaries, uncertainty and earlier comparison aggregates. No trial directories are retained.', '',
               'Inference: `python -m src.tasks.rfc_bench.evaluate_detection --variant semantic_consistency --threshold 0.20`. Default execution discards temporary raw outputs; retain a selected dated delivery only with `--output-dir`.', '']
    (paths.RUNS / 'results.md').write_text('\n'.join(report), 'utf-8')
    out = paths.REPO / 'docs' / 'presentation'
    out.mkdir(parents=True, exist_ok=True)
    imgs = out / 'imgs'
    imgs.mkdir(exist_ok=True)
    charts(audit, imgs)
    (out / 'verified_results.json').write_text(json.dumps(audit, indent=2), 'utf-8')
    slides = []

    def add(title, body, notes):
        slides.append((title, body, notes))

    def p(text, cls=''):
        return f'<p class="{cls}">{text}</p>'

    full = audit['e1_full']; probes = audit['probes']['1600']['results']
    lex = probes['lexical TF-IDF']; partial = audit['partial_e5']
    partial_ref = partial['comparison']['e1_same_valid_items']
    heldout = improvement['datasets']['heldout']; confirmation = improvement['datasets']['confirmation']
    add('Calibrating financial news manipulation detection',
        p('CS277 · Reference-free paragraph detection · 6 November 2026', 'sub') +
        p('Local semantic checks and a decision threshold fitted on separate tickers.', 'lead') +
        f'<div class="numbers"><div><strong>{heldout["candidate"]["acc"]:.2%}</strong><span>Historical held-out set</span></div><div><strong>{confirmation["candidate"]["acc"]:.2%}</strong><span>Fresh confirmation set</span></div></div>' +
        p('962 held-out items and 800 fresh items. Prompt and threshold frozen before both evaluations.', 'lead') +
        p('Rule-built edits; development-calibrated, not zero-shot. The stricter promotion rule is assessed separately.', 'note'),
        'The intervention targets an overly conservative decision boundary and insufficient attention to local semantic edits. The threshold was selected using 638 development items on seven tickers. The historical held-out cohort has 34 other tickers, and the confirmation cohort has 62 entirely new tickers. Both have contemporaneous E1 controls. We distinguish exceeding 65 percent from satisfying the additional four-point and category-consistency promotion rule.')

    add('Task definition and research question',
        table(['Component', 'Definition'], [['Input', 'One financial news paragraph; no counterpart or retrieval'],
            ['Final decision', 'Faithful / manipulated; semantic score thresholded at 0.20'], ['Stored label', '0 = original; 1 = edited'],
            ['Decision metric', 'Accuracy among valid outputs on length ratios 0.85–1.15'],
            ['Required reporting', 'Valid, invalid and missing counts; macro-F1, MCC and category results']]) +
        p('Can local semantic checks and development-only calibration improve detection beyond the 65% strong bar?', 'lead') +
        p('A fluent edit may be impossible to verify from the paragraph alone. Plausibility is not evidence that its external facts are correct.', 'note'),
        'Each original and its edit becomes a separate input. The detector never sees their relationship. Labels record which text the construction process changed; the news originals themselves have not received an independent truth audit. This distinction limits what accuracy means. The promotion criterion was fixed at a gain of at least four percentage points on the length-matched items, with consistent direction across categories.')

    add('Original data construction and acceptance gates',
        table(['Stage', 'Observed result'], [
            ['Source', 'Local CMIN financial news; 41 tickers'],
            ['Build log', f'{audit["data"]["records"]:,} records; 800 accepted pairs; {audit["data"]["rejected_records"]:,} rejected records'],
            ['Rule edits', '200 each: Flipping, Numerical, Sentiment, Causal'],
            ['Length / overlap gates', 'Ratio 0.70–1.35; token Jaccard ≥ 0.35'],
            ['Observed accepted range', 'Length 0.986–1.069; Jaccard 0.857–1.000'],
            ['Numeric gate', 'Preserve numbers except in Numerical, which must change a number']]) +
        p('800 pairs yield 1,600 items. Every item falls inside the decision band of 0.85–1.15.', 'lead') +
        p('The gates check mechanical constraints. They do not establish semantic validity, label invariance, or expert approval.', 'note'),
        'The released benchmark omits the original paragraphs. Only 87 URL-reconstructed pairs were available, so that set is retained for continuity. The primary set uses real CMIN paragraphs and deterministic rules. There are no duplicate normalized originals among the 800 accepted pairs. Length matching is automatic for this set; that does not remove lexical shortcuts or establish that every edit is a valid manipulation. A different-family generator and human review remain future work.')

    example = next(r for r in pairs if r['category'] == 'flipping' and 'AbbVie' in r['original'])
    original_html, edited_html = highlight_changes(example['original'], example['perturbed'])
    add('A real accepted input pair',
        '<div class="columns"><div><h2>Original · label 0</h2><blockquote>' + original_html +
        '</blockquote></div><div><h2>Edited · label 1</h2><blockquote>' + edited_html + '</blockquote></div></div>' +
        p(f'Pair {html.escape(example["id"])} · ticker {html.escape(example["ticker"])} · length ratio {example["checks"]["len_ratio"]:.3f} · Jaccard {example["checks"]["token_jaccard"]:.3f}', 'note') +
        p('<mark class="original">Original wording</mark> and <mark class="edited">edited wording</mark> mark the exact change. The detector sees each text separately.', 'small'),
        'This is an actual accepted pair, not a fabricated illustration. The rule reverses the direction in the source paragraph while preserving the surrounding content. The detector may exploit a tension with the surrounding wording, or may simply judge either version plausible. The pair construction provides the evaluation labels, but a fluent directional reversal is not guaranteed to create a contradiction.')

    row = next(r for r in predictions['E1'] if r['label'] == 1 and r['pred'] == 0)
    output = {k: row[k] for k in ('pair_id', 'category', 'ticker', 'label', 'side', 'raw', 'pred')}
    add('The actual prompt and stored prediction',
        '<div class="columns"><div><h2>E1 system message</h2><pre>' + html.escape(prompts.build_messages('zero_shot', row['text'])[0]['content']) +
        '</pre><p class="small">User template: Paragraph, followed by the full text, then “Is this paragraph faithful (TRUE) or manipulated (FALSE)?”</p></div><div><h2>Selected fields from a saved row</h2><pre>' + html.escape(json.dumps(output, indent=2)) +
        '</pre><p class="small">This edited paragraph was called TRUE: a false negative. The JSONL also retains its full text and token usage.</p></div></div>' +
        p('The detector receives text and instructions. Labels, category and ticker metadata are stored for scoring, not added as answers to the prompt.', 'note'),
        'The system message shown here is read directly from prompts.py. The output is a real saved false negative from the contemporaneous E1 control. Its true label is edited, but the response TRUE maps to predicted label zero. This is a concrete false negative. The retained E1 control is recalculated from saved predictions. Earlier alternative experiments are represented by their final aggregates; their per-item files have been discarded. The verified-results JSON records input-file hashes.')

    add('Earlier variants on one matched evaluation set',
        table(['ID', 'Variant', 'Intervention'], [['E1', 'Zero-shot', 'One binary verdict'], ['E2', 'Verify', 'List suspicious claims, then verdict'],
              ['E3', 'Two examples', 'Two demonstrations before the target paragraph'], ['E4', 'Three-way', 'ACCEPT / SUSPECT / REJECT mapped to binary'],
              ['E5', 'Verify + thinking', 'E2 prompt with thinking alias and 16,384-token budget'], ['E6', 'Self-contrast', 'Generate a reconstruction, then choose A or B']]) +
        p('200 pairs / 400 items; 50 pairs per category; 18 tickers. E1 is rescored on the identical item keys.', 'lead') +
        p('Requested evaluator aliases: deepseek-chat and deepseek-reasoner. Saved summaries report deepseek-flash. E6b is implemented but unrun.', 'note'),
        'The ladder contains one reference and five interventions. It is not six independent improvements. E5 changes the reasoning setting while retaining the verification prompt. E6 uses two model calls but has no external reference. E6b adds an explicit equivalence choice and a detail-preserving rewrite, but has no measured result and is excluded from the results table. All six measured runs have 400 saved rows and zero invalid verdicts.')

    rows = []
    for v, name in NAMES.items():
        m = audit['ladder'][v]
        rows.append([v + ' ' + name, m['items'], f'{m["acc"]:.4f}', f'{m["len_matched"]["acc"]:.4f}', m['invalid'], f'{m["macro_f1"]:.4f}', f'{m["mcc"]:.4f}'])
    add('Earlier variants did not qualify for promotion',
        table(['Variant', 'Items', 'Accuracy', 'Length-matched', 'Invalid', 'Macro-F1', 'MCC'], rows) +
        p('E5: 64.50% versus E1: 63.00%. Gain: 1.50 percentage points; required gain: 4.00.', 'lead') +
        p('E5 category changes: Flipping +5, Numerical +11, Sentiment −3, Causal −7 percentage points. Direction is mixed.', 'note'),
        'The table uses identical input identities, rather than comparing summaries from different runs. All item counts and metrics reproduce the saved evidence. E5 has the largest accuracy but falls short of the effect-size criterion and loses on two categories. E2, E3, E4 and E6 are below E1. The result is no promotion, not proof that prompting can never help. The full E1 anchor is 1,012 correct of 1,600, or 63.25%, with macro-F1 0.6059 and MCC 0.3102.')

    add('Earlier prompt comparison: 400 matched items',
        (imgs / 'fig_ladder.svg').read_text('utf-8') +
        p('Bar axes start at zero. The 67% line is the required +4-point margin above the 63% matched E1 reference.', 'note'),
        'The chart shows the same 400-item comparison as the table. E6 drops to 49.75%, with MCC close to zero. A self-generated rewrite cannot supply independent evidence of external facts. Detail loss and the forced A/B choice are plausible explanations for this failure, but these are hypotheses rather than identified causes. The unrun E6b protocol was designed to test part of that explanation.')

    surface_rows = [[name, f'{r["acc"]:.4f}', f'{r["macro_f1"]:.4f}', f'{r["mcc"]:.4f}'] for name, r in probes.items()]
    add('Surface cues remain predictive after correcting the probe',
        '<div class="columns"><div class="chart">' + (imgs / 'fig_categories.svg').read_text('utf-8') + '</div><div>' +
        table(['Control', 'Accuracy', 'Macro-F1', 'MCC'], surface_rows) +
        p('All 1,600 items; pooled out-of-fold metrics. Length-matched accuracy equals accuracy.', 'small') +
        p('Vocabulary, IDF and scaling are fitted inside each training fold. Five folds separate tickers.', 'small') + '</div></div>' +
        p('Supervised controls receive labeled training items. This comparison diagnoses available surface signal; it does not isolate the LLM’s reasoning ability.', 'note'),
        'The original probe fitted its vocabulary and scaling globally, and reported unweighted fold means beside pooled length-matched accuracy. That mixed denominators and exposed preprocessing to held-out text. The corrected pipeline fits preprocessing inside each training fold and pools all out-of-fold predictions. Lexical accuracy is now 69.50%, style 51.44%, and combined 68.00%. The chart uses lexical-only category scores, not the combined model mislabeled as lexical in prior text. Supervised and zero-shot results have different information budgets.')

    add('The interrupted E5 run is descriptive evidence',
        table(['Quantity', 'Verified value'], [['Planned / saved / missing', f'1,600 / {partial["items"]:,} / {partial["missing_items"]}'],
            ['Valid / invalid among saved', f'{partial["n_valid"]:,} / {partial["invalid"]}'],
            ['Complete pairs / one-sided pairs', f'{partial["complete_pairs"]} / {partial["partial_pairs"]}'],
            ['E5 accuracy on 1,361 valid saved items', f'{partial["acc"]:.4f}'],
            ['E1 on those identical 1,361 items', f'{partial_ref["acc"]:.4f}'],
            ['Difference on common valid items', f'{100*(partial["acc"]-partial_ref["acc"]):.2f} percentage points (rounded)']]) +
        p('238 missing items are not valid predictions. One invalid response among the saved rows does not mean the planned run completed.', 'lead') +
        p('No promotion or stable-effect claim follows from this incomplete, overlapping extension.', 'note'),
        'The interrupted run has 1,362 rows, covering 680 complete pairs and two one-sided pairs. One row is invalid, leaving 1,361 for accuracy. E5 gets 879 correct, while E1 gets 867 correct on exactly those same items. The exact difference is 12 divided by 1,361, about 0.88 percentage points. Comparing 64.58% to E1 on the entire 1,600-item set exaggerates that difference. This is not an independent replication, because it reuses data from the original ladder, and the missing items may be selective.')

    add('Diagnosed failure and the targeted change',
        table(['Development comparison', 'Accuracy', 'Originals correct', 'Edits detected'], [
            ['Historical E1', '61.29%', '—', '—'],
            ['Local semantic checks; threshold 0.50', '64.89%', '300 / 319', '114 / 319'],
            ['Same scores; fitted threshold 0.20', '67.24%', '275 / 319', '154 / 319']]) +
        p('Threshold correction recovered 40 edits at the cost of 25 originals: 15 net correct decisions.', 'lead') +
        p('Four checks: direction and actors; numerical constraints; intensity and grammar; causal links. One call, one score, no reconstruction or ensemble.', 'note'),
        'The historical full E1 result accepted 89.25 percent of originals but detected only 37.25 percent of edits. We introduced a semantic-check rubric and calibrated its operating point rather than repeatedly sampling outputs. Calibration uses a fixed grid on development accuracy. Seven development tickers are disjoint from the historical held-out test; the fresh confirmation excludes all original tickers. The score parser reads the explicit final field, including same-line formatting, without consulting labels.')

    add('Frozen detector on two evaluation sets',
        (imgs / 'fig_improvement.svg').read_text('utf-8') +
        p('The 0.20 threshold was selected on development data. Both test cohorts retain every planned item; invalid counts are reported in the final summary.', 'note'),
        'Each test includes an original zero-shot control rerun against the same provider at the same time. The uncalibrated semantic result uses the same model scores with a fixed 0.50 threshold, so no extra samples or averaging are involved. The fresh test is one fixed construction from 62 unused tickers, using unchanged edit rules. It is not resampled after inspecting accuracy.')

    add('Category direction and promotion remain separate',
        table(['Category', 'Held-out E1', 'Candidate', 'Fresh E1', 'Candidate'], [
            [c.title(), f"{heldout['reference']['per_category'][c]:.2%}", f"{heldout['candidate']['per_category'][c]:.2%}",
             f"{confirmation['reference']['per_category'][c]:.2%}", f"{confirmation['candidate']['per_category'][c]:.2%}"]
            for c in ('flipping', 'numerical', 'sentiment', 'causal')]) +
        p(f"Held-out gain: {100*heldout['gain']:+.2f} points. Fresh gain: {100*confirmation['gain']:+.2f} points.", 'lead') +
        p('Strong score: at least 65%. Promotion additionally requires at least +4 points and consistent category direction. Small category losses must remain visible.', 'note'),
        'The numerical category contains changes that remain plausible and unconstrained by the paragraph. Such edits may require evidence unavailable in this task. We do not hide these failures by changing the dataset or selecting a threshold after evaluating either cohort.')

    add('What the final evidence supports',
        '<div class="columns"><div><h2>Measured</h2>' +
        p(f"Historical held-out accuracy: {heldout['candidate']['acc']:.2%}; fresh confirmation: {confirmation['candidate']['acc']:.2%}.") +
        p('Semantic checks plus a fitted decision threshold improve aggregate detection relative to concurrent E1 controls.') +
        p('The stricter promotion rule is reported independently of the 65% strong-score target.') +
        '</div><div><h2>Limits</h2>' +
        p('Plausible numerical edits can remain indistinguishable without outside facts.') +
        p('The construction rules have no independent expert validity audit.') +
        p('Development labels calibrate the detector; this is not a zero-shot or published-benchmark claim.') + '</div></div>' +
        p('Only final dated results, the executed notebooks, reusable code and this presentation are retained.', 'note'),
        'The fresh confirmation addresses reuse of the historical dataset, but both test sets share the rules-v1 construction and source corpus. Passing a numerical score bar does not establish broad misinformation reliability. The paired ticker-bootstrap intervals and near-duplicate sensitivity are included in the final result summary. No trial raw files or agent diagnostic artifacts are retained.')

    add('Deliverables and reproducible inference',
        table(['Artifact', 'Use'], [['Final dated results', 'Candidate decisions, concurrent controls and consolidated metrics'],
            ['Detection notebook', 'Threshold curve, two test comparisons and category/error plots'],
            ['Semantic-consistency evaluator', 'One paragraph, one score, threshold 0.20'],
            ['Marp presentation + imgs/', 'Editable slide source and current exports']]) +
        '<pre>python -m src.tasks.rfc_bench.evaluate_detection\n  --variant semantic_consistency --threshold 0.20</pre>' +
        p('Default experiment execution leaves no raw output files. Retaining a selected delivery requires an explicit --output-dir.', 'note'),
        'The source prompt, development ticker split and calibrated threshold are recorded with hashes. The candidate and reference calls were performed in this improvement run. Final outputs contain both evaluations and their limitations, while all development raw data, temporary runs, logs and render checks are removed after verification.')

    css = '''section{display:block;padding:44px 52px 48px;background:white;font-family:Arial,sans-serif;color:#18232d;font-size:21px}
h1{font-size:34px;line-height:1.15;margin:0 0 28px;color:#16334b} h2{font-size:23px;margin:0 0 14px}
p{font-size:21px;line-height:1.4;margin:18px 0}.lead{font-size:25px;line-height:1.35}.sub,.note,.small{font-size:17px;line-height:1.4;color:#4b5965}
.note{border-top:1px solid #ccd6dd;padding-top:12px;margin-top:20px}
.columns{display:flex;gap:32px}.columns>div{flex:1;min-width:0}
table{display:table;border-collapse:collapse;width:100%;font-size:18px;line-height:1.3;margin:0}tr{background:transparent!important}
th{text-align:left;color:#164766;border:0;border-bottom:2px solid #708796;padding:10px 8px}td{border:0;border-bottom:1px solid #dce3e8;padding:11px 8px;vertical-align:top}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:17px/1.45 Consolas,monospace;background:#f3f6f8;padding:18px;margin:0}
blockquote{font-size:21px;line-height:1.5;margin:0;padding:12px 0;border:0;border-top:3px solid #0072b2;color:#18232d}
mark{padding:1px 5px;border-radius:3px;font-weight:bold;color:#18232d}mark.original{background:#cdeef6;border-bottom:3px solid #0072b2}mark.edited{background:#ffe0ac;border-bottom:3px solid #b45b00}
.numbers{display:flex;gap:100px;margin:38px 0}.numbers strong{font-size:72px;color:#0072b2;display:block}.numbers span{font-size:24px}
img.plot{width:100%;height:430px;object-fit:contain;display:block}.chart img.plot{height:385px}footer,section::after{font-size:13px;color:#6b7280}
'''
    rendered = []
    for title, body, note in slides:
        for name in ('fig_ladder.svg', 'fig_categories.svg', 'fig_improvement.svg'):
            body = body.replace((imgs / name).read_text('utf-8'), f'<img class="plot" src="imgs/{name}" alt="{name[:-4]}" />')
        rendered.append(f'# {title}\n\n{body}\n\n<!--\n{note}\n-->')
    frontmatter = ('---\nmarp: true\ntheme: default\nsize: 16:9\npaginate: true\n'
                   'title: Financial news manipulation detection\n'
                   'footer: "CS277 · CMIN detection experiment · 2026-11-06"\nstyle: |\n' +
                   '\n'.join('  ' + line for line in css.splitlines()) + '\n---\n\n')
    (out / 'RFC-BENCH_task1_deck.md').write_text(frontmatter + '\n\n---\n\n'.join(rendered) + '\n', 'utf-8')
    notes = ['# CS277 Task-1 results: speaker notes', '', 'Verified 2026-11-06. Approximately 10–12 minutes. The separate member-3 paper script remains three minutes.', '']
    for i, (title, _, text) in enumerate(slides, 1):
        notes += [f'## Slide {i}: {title}', '', text, '']
    notes += ['## Reproduce', '', 'From CS277_proj, with Python plus NumPy, SciPy, scikit-learn and matplotlib:', '',
              '```text', 'python -m unittest discover -s tests -v',
              'jupyter lab src/tasks/rfc_bench/surface_analysis.ipynb',
              'jupyter lab src/tasks/rfc_bench/detection_experiments.ipynb',
              'python -m src.tasks.rfc_bench.presentation', '```', '',
              'Export `RFC-BENCH_task1_deck.md` using Marp CLI with `--html --allow-local-files --pptx` (or `--pdf`). Marp exports rendered slides and presenter notes; edit the Markdown to change slide content. The notebooks default to offline work.', '',
              '## Evidence sources', '']
    notes += [f'- `{s["path"]}` (SHA-256 `{s["sha256"]}`)' for s in audit['sources']]
    (out / 'RFC-BENCH_task1_speaker_notes.md').write_text('\n'.join(notes), 'utf-8')
    print(f'Wrote {len(slides)} Marp slides, highlighted text, charts, notes and verified_results.json to {out}')


if __name__ == '__main__':
    main()
