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
    """Read the retained result; completed comparisons survive as aggregates only."""
    result_file = paths.RUNS / 'summary.json'
    prediction_file = paths.RUNS / 'predictions.jsonl'
    pair_file = paths.DATA / 'cmin-pairs' / 'pairs.jsonl'
    audit = json.loads(result_file.read_text('utf-8'))
    rows = [json.loads(line) for line in prediction_file.read_text('utf-8').splitlines() if line.strip()]
    pairs = evaluate_detection.read_pairs(pair_file)
    expected = {key(r): r for r in evaluate_detection.load_items(pair_file, None)}
    if len({key(r) for r in rows}) != len(rows) or {key(r) for r in rows} != set(expected):
        raise ValueError('retained predictions must cover the current pair file exactly once')
    for row in rows:
        if any(row[k] != expected[key(row)][k] for k in ('text', 'label', 'category', 'ticker')):
            raise ValueError('retained prediction differs from the current dataset')
    if metrics(rows) != audit['e1_full']:
        raise ValueError('retained predictions do not match the final summary')
    subset_keys = {key(r) for r in evaluate_detection.load_items(pair_file, 200)}
    matched = metrics([r for r in rows if key(r) in subset_keys])
    if any(audit['ladder']['E1'][k] != value for k, value in matched.items()):
        raise ValueError('matched reference differs from the final comparison')
    audit['sources'] = [{'path': str(f), 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()}
                        for f in (result_file, prediction_file, pair_file)]
    return audit, pairs, {'E1': rows}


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
    for name in ('fig_ladder.svg', 'fig_categories.svg'):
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
    descriptions = {
        'E1': 'Direct paragraph classification (retained)',
        'E2': 'List suspicious claims before classifying',
        'E3': 'Classify after two labeled examples',
        'E4': 'Accept / suspect / reject mapped to binary',
        'E5': 'List suspicious claims with extended reasoning',
        'E6': 'Compare the paragraph with a generated reconstruction',
    }
    report = ['# Financial-news detection — 6 November 2026', '',
              '**Retained research reference: direct paragraph classification (E1).** It meets the numerical minimum, but not the strong bar; no alternative met the promotion rule.', '',
              f"Full retained result: **{audit['e1_full']['acc']:.2%} accuracy** on 1,600 items; 0 invalid.", '',
              '`predictions.jsonl` contains the retained method’s individual decisions. `summary.json` contains its metrics and final comparison aggregates. The executed detection notebook is the visual report.', '',
              '## Completed prompt comparison', '',
              '| Method | Accuracy on the same 400 items |', '|---|---:|']
    report += [f"| {descriptions[v]} | {audit['ladder'][v]['acc']:.2%} |" for v in NAMES]
    report += ['', 'Required: at least +4 percentage points over E1 and consistent improvement across categories. The strongest alternative gained only 1.5 points with mixed category direction. These are completed prompt experiments, not pending verification tasks.', '',
               'Full-set lexical/style controls: lexical 69.50%, style 51.44%, combined 68.00%. They are supervised diagnostics, not replacement zero-shot detectors.', '',
               'The interrupted reasoning extension remains descriptive only: 1,362 saved of 1,600 planned; its final aggregate is in summary.json. Alternative raw outputs and diagnostic files have been disposed of.', '',
               'This folder was assembled on 6 November. The retained model predictions were generated on 5 November; no model rerun is implied by the delivery date.', '']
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
    add('Detecting financial news manipulation',
        p('CS277 · RFC-BENCH Task 1 · 6 November 2026', 'sub') +
        p('Can a model identify a minimal factual edit from a single paragraph?', 'lead') +
        f'<div class="numbers"><div><strong>{full["acc"]:.2%}</strong><span>LLM zero-shot</span></div><div><strong>{lex["acc"]:.2%}</strong><span>Supervised lexical control</span></div></div>' +
        p('1,600 balanced CMIN items. No tested prompt variant clears the registered promotion rule.', 'lead') +
        p('Our own rule-built probe. Absolute scores are not comparable to the published RFC-BENCH benchmark.', 'note'),
        'We study detection when the model receives one paragraph without a reference. On 800 locally built pairs, the zero-shot LLM gets 63.25% accuracy. A supervised lexical classifier gets 69.50% using predictions from held-out ticker folds. These are different learning settings, so the control measures exploitable surface signal. It is not a like-for-like zero-shot model ranking. Our main controlled comparison is the six-variant LLM ladder on exactly the same 400 items.')

    add('Task definition and research question',
        table(['Component', 'Definition'], [['Input', 'One financial news paragraph; no counterpart or retrieval'],
            ['Expected response', 'TRUE = faithful; FALSE = manipulated'], ['Stored label', '0 = original; 1 = edited'],
            ['Decision metric', 'Accuracy among valid outputs on length ratios 0.85–1.15'],
            ['Required reporting', 'Valid, invalid and missing counts; macro-F1, MCC and category results']]) +
        p('Does verification, demonstration, a finer verdict, thinking, or self-generated comparison improve E1 by at least 4 percentage points?', 'lead') +
        p('A fluent edit may be impossible to verify from the paragraph alone. Plausibility is not evidence that its external facts are correct.', 'note'),
        'Each original and its edit becomes a separate input. The detector never sees their relationship. Labels record which text the construction process changed; the news originals themselves have not received an independent truth audit. This distinction limits what accuracy means. The promotion criterion was fixed at a gain of at least four percentage points on the length-matched items, with consistent direction across categories.')

    add('Data construction and acceptance gates',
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

    row = predictions['E1'][0]
    output = {k: row[k] for k in ('pair_id', 'category', 'ticker', 'label', 'side', 'raw', 'pred')}
    add('The actual prompt and stored prediction',
        '<div class="columns"><div><h2>E1 system message</h2><pre>' + html.escape(prompts.build_messages('zero_shot', row['text'])[0]['content']) +
        '</pre><p class="small">User template: Paragraph, followed by the full text, then “Is this paragraph faithful (TRUE) or manipulated (FALSE)?”</p></div><div><h2>Selected fields from a saved row</h2><pre>' + html.escape(json.dumps(output, indent=2)) +
        '</pre><p class="small">This edited Sentiment item was called TRUE: a false negative. The JSONL also retains its full text and token usage.</p></div></div>' +
        p('The detector receives text and instructions. Labels, category and ticker metadata are stored for scoring, not added as answers to the prompt.', 'note'),
        'The system message shown here is read directly from prompts.py. The output is a real saved prediction about Elastic, associated with AMZN in the source metadata. Its true label is edited, but the response TRUE maps to predicted label zero. This is a concrete false negative. The retained E1 result is recalculated from saved predictions. Completed alternative experiments are represented by their final aggregates; their per-item files have been discarded. The verified-results JSON records input-file hashes.')

    add('Six variants on one matched evaluation set',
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
    add('The best estimate does not meet the promotion rule',
        table(['Variant', 'Items', 'Accuracy', 'Length-matched', 'Invalid', 'Macro-F1', 'MCC'], rows) +
        p('E5: 64.50% versus E1: 63.00%. Gain: 1.50 percentage points; required gain: 4.00.', 'lead') +
        p('E5 category changes: Flipping +5, Numerical +11, Sentiment −3, Causal −7 percentage points. Direction is mixed.', 'note'),
        'The table uses identical input identities, rather than comparing summaries from different runs. All item counts and metrics reproduce the saved evidence. E5 has the largest accuracy but falls short of the effect-size criterion and loses on two categories. E2, E3, E4 and E6 are below E1. The result is no promotion, not proof that prompting can never help. The full E1 anchor is 1,012 correct of 1,600, or 63.25%, with macro-F1 0.6059 and MCC 0.3102.')

    add('Matched prompt comparison',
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

    add('What the evidence supports',
        '<div class="columns"><div><h2>Supported</h2>' +
        p('E1: 63.25% meets the 60% minimum on this rule-built set; the 65% strong bar is unmet.') +
        p('No measured intervention satisfies the +4-point promotion rule and consistent category direction.') +
        p('A supervised lexical classifier exploits substantial signal in these edits.') +
        '</div><div><h2>Still unresolved</h2>' +
        p('Generality beyond one evaluator family and this construction process.') +
        p('Human accuracy and expert validity of the accepted edits.') +
        p('Performance of E6b or a different-family generator.') + '</div></div>' +
        p('Our scores do not reproduce the paper’s absolute benchmark results. Calling 63.25% “at chance” or proving a reasoning deficit would overstate the evidence.', 'note'),
        'The task is challenging, but the observed E1 result is 13.25 percentage points above a balanced 50% reference. The minimum bar is met by several measured variants, including E1, E3, E4 and E5. None reaches the registered 65% strong bar on the complete ladder, and none qualifies for promotion. Neither a supervised lexical advantage nor an unsuccessful prompt intervention identifies a general reasoning limitation. The original paper’s different tasks and data must remain separate from our results.')

    add('Deliverables and research handoff',
        table(['Delivered', 'Use'], [['12-slide deck + speaker notes', 'Present the problem, data, methods, results and limits'],
            ['Verified results JSON', 'Item counts, matched metrics, control outputs and source hashes'],
            ['Offline code and regression tests', 'Recompute the report without new API calls'],
            ['Member-3 paper package', 'Separate 3-slide paper summary, script, shared facts and backups']]) +
        p('Further experiments: validate edits with reviewers, restore generator access, then run registered E6b and a planned complete comparison.', 'lead') +
        p('Current handoff: no prompt variant promoted. The complete ladder is decision-ready; the interrupted extension is not.', 'note'),
        'The deliverable is an auditable experimental result, including negative outcomes. The code fixes address client routing, retained failure rows, E6b parsing and fold-local feature fitting. The paper-summary member-3 package remains separate from our own experiments. No new API experiment was launched during this recovery. Generator availability remains unverified after fixing the routing bug, so earlier 401 errors are not sufficient to diagnose that provider. Future runs should begin with a small authorized connectivity check and an explicit experimental plan.')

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
        for name in ('fig_ladder.svg', 'fig_categories.svg'):
            body = body.replace((imgs / name).read_text('utf-8'), f'<img class="plot" src="imgs/{name}" alt="{name[:-4]}" />')
        rendered.append(f'# {title}\n\n{body}\n\n<!--\n{note}\n-->')
    frontmatter = ('---\nmarp: true\ntheme: default\nsize: 16:9\npaginate: true\n'
                   'title: Financial news manipulation detection\n'
                   'footer: "CS277 · CMIN detection experiment · 2026-11-06"\nstyle: |\n' +
                   '\n'.join('  ' + line for line in css.splitlines()) + '\n---\n\n')
    (out / 'RFC-BENCH_task1_deck.md').write_text(frontmatter + '\n\n---\n\n'.join(rendered) + '\n', 'utf-8')
    notes = ['# CS277 Task-1 results: speaker notes', '', 'Verified 2026-11-06. Approximately 8–10 minutes. The separate member-3 paper script remains three minutes.', '']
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
