"""Offline regressions for the interrupted RFC-BENCH handoff."""

import contextlib
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.tasks.rfc_bench import llm_client, evaluate_detection, surface_baselines


class ClientTests(unittest.TestCase):
    def test_generator_override_uses_its_own_host_and_model(self):
        response = io.BytesIO(b'{"choices":[{"message":{"content":"TRUE"}}]}')
        with patch.object(llm_client, 'config', side_effect=AssertionError('evaluator config used')), \
                patch.object(llm_client.urllib.request, 'urlopen', return_value=response) as send:
            result = llm_client.chat([], base='https://generator.example/v1/',
                                     key='test-key', model='generator')
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, 'https://generator.example/v1/chat/completions')
        self.assertEqual(request.get_header('Authorization'), 'Bearer test-key')
        self.assertEqual(json.loads(request.data)['model'], 'generator')
        self.assertEqual(result['model'], 'generator')

    def test_balance_failure_is_not_retried_or_leaked(self):
        error = urllib.error.HTTPError('https://example.test', 402, 'balance', {},
                                       io.BytesIO(b'bad test-key'))
        with patch.object(llm_client.urllib.request, 'urlopen', side_effect=error) as send, \
                patch.object(llm_client.time, 'sleep') as sleep:
            with self.assertRaisesRegex(llm_client.ChatError, r'HTTP 402: bad \[redacted\]'):
                llm_client.chat([], base='https://example.test', key='test-key', model='test')
        self.assertEqual(send.call_count, 1)
        sleep.assert_not_called()


class RunnerTests(unittest.TestCase):
    def test_semantic_score_is_an_explicit_final_field(self):
        self.assertEqual(evaluate_detection.parse_semantic_score('Evidence: 75% growth.\nSCORE: 60'), .6)
        self.assertEqual(evaluate_detection.parse_semantic_score('Evidence: 75% growth. SCORE: 60'), .6)
        for text in ('SCORE: 101', 'SCORE: -5', 'SCORE: 60 then 80', 'No score available'):
            self.assertIsNone(evaluate_detection.parse_semantic_score(text))

    def test_calibration_rejects_heldout_tickers(self):
        items = [{'ticker': 'AMZN', 'label': 0}, {'ticker': 'AMZN', 'label': 1}]
        threshold = evaluate_detection.calibrate_threshold(items, [.2, .4])
        self.assertGreater(threshold, .2)
        self.assertLessEqual(threshold, .4)
        with self.assertRaisesRegex(ValueError, 'development tickers'):
            evaluate_detection.calibrate_threshold([{'ticker': 'AAPL', 'label': 0}], [.2])

    def test_equivalent_is_a_verdict_not_an_incidental_word(self):
        for text, expected in [('EQUIVALENT', 0), ('B', 0), ('A', 1),
                               ('A has the same subject. VERDICT: A', 1),
                               ('Not equivalent. VERDICT: A', 1),
                               ('They discuss the same event', None),
                               ('A and B are not equivalent', None),
                               ('**VERDICT: EQUIVALENT**', 0)]:
            with self.subTest(text=text):
                self.assertEqual(evaluate_detection.parse_equiv(text), expected)

    def test_failed_calls_are_saved_and_rescore_identically(self):
        with tempfile.TemporaryDirectory(prefix='cs277-test-') as temp:
            root = Path(temp)
            pairs = root / 'pairs.jsonl'
            pairs.write_text(json.dumps({'id': 'p', 'category': 'flipping', 'ticker': 'T',
                                          'original': 'up', 'perturbed': 'down',
                                          'len_ratio': 1.0}) + '\n', encoding='utf-8')
            with patch('sys.argv', ['runner', '--pairs', str(pairs), '--concurrency', '1',
                                    '--output-dir', str(root / 'runs' / '261106-direct-classification')]), \
                    patch.object(evaluate_detection.paths, 'RUNS', root / 'runs'), \
                    patch.object(llm_client, 'chat', side_effect=llm_client.ChatError('offline failure')), \
                    patch.object(llm_client, 'config', return_value={'model': 'test'}), \
                    contextlib.redirect_stdout(io.StringIO()):
                evaluate_detection.main()
                evaluate_detection.main()  # Replace the previous result; never append or archive.
                latest = root / "runs" / "261106-direct-classification" / "predictions.jsonl"
                previous = latest.read_bytes()
                with patch.object(llm_client, "chat", side_effect=RuntimeError("interrupted")), \
                        self.assertRaisesRegex(RuntimeError, "interrupted"):
                    evaluate_detection.main()
                self.assertEqual(latest.read_bytes(), previous)
                with patch('sys.argv', ['runner', '--pairs', str(pairs)]), \
                        patch.object(evaluate_detection, 'copyfile') as copy:
                    evaluate_detection.main()
                    copy.assert_not_called()  # Completed experiments retain no per-arm files.
            self.assertEqual([p.name for p in (root / "runs").iterdir()], ["261106-direct-classification"])
            out = next((root / 'runs').iterdir())
            rows = [json.loads(line) for line in (out / 'predictions.jsonl').read_text().splitlines()]
            summary = json.loads((out / 'summary.json').read_text())
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row['error'] == 'offline failure' for row in rows))
            self.assertEqual(summary['invalid'], 2)
            self.assertEqual(evaluate_detection.score(rows, [r['pred'] for r in rows])['invalid'], 2)


class SurfaceBaselineTests(unittest.TestCase):
    def test_preprocessing_is_fitted_on_training_text_only(self):
        texts = np.array(['common alpha up', 'common alpha down',
                          'common beta up', 'common beta down',
                          'common gamma up', 'common gamma down'])
        y = np.array([0, 1, 0, 1, 0, 1])
        groups = np.array(['A', 'A', 'B', 'B', 'C', 'C'])
        original = surface_baselines.TfidfVectorizer.fit_transform
        fitted = []

        def capture(vectorizer, docs, *args, **kwargs):
            result = original(vectorizer, docs, *args, **kwargs)
            fitted.append((list(docs), set(vectorizer.vocabulary_)))
            return result

        with patch.object(surface_baselines.TfidfVectorizer, 'fit_transform', capture):
            result = surface_baselines.cv_score(texts, y, groups, np.ones(6), 3,
                                          'lexical TF-IDF', ['flipping'] * 6)
        self.assertEqual(len(fitted), 3)
        for docs, vocabulary in fitted:
            self.assertEqual(len(docs), 4)
            held_out_word = next(word for word in ['alpha', 'beta', 'gamma']
                                 if not any(word in doc for doc in docs))
            self.assertNotIn(held_out_word, vocabulary)
        self.assertEqual(result['acc'], np.mean(y == result['oof_predictions']))
        self.assertEqual(result['acc'], result['acc_len_matched'])
        for fold in result['folds']:
            self.assertFalse(set(fold['train_tickers']) & set(fold['test_tickers']))

    def test_style_scaling_learns_only_train_statistics(self):
        train = ['common short', 'common longer text']
        features = surface_baselines.make_pipeline(
            surface_baselines.FunctionTransformer(surface_baselines.style_matrix),
            surface_baselines.StandardScaler())
        features.fit(train)
        mean = features[-1].mean_.copy()
        features.transform(['unexpected ' * 1000])
        np.testing.assert_equal(features[-1].mean_, mean)
        np.testing.assert_allclose(mean, surface_baselines.style_matrix(train).mean(0))


class PresentationTests(unittest.TestCase):
    def test_highlights_preserve_source_and_only_mark_changes(self):
        import html
        import re
        from src.tasks.rfc_bench.presentation import highlight_changes
        original = 'Revenue <forecast> rose 8% after gaining approval.'
        edited = 'Revenue <forecast> rose 8% after losing approval.'
        left, right = highlight_changes(original, edited)
        self.assertIn('<mark class="original">gaining</mark>', left)
        self.assertIn('<mark class="edited">losing</mark>', right)
        for actual, expected in ((left, original), (right, edited)):
            self.assertEqual(html.unescape(re.sub(r'</?mark[^>]*>', '', actual)), expected)
            self.assertNotIn('<forecast>', actual)
        self.assertEqual(highlight_changes(original, original),
                         (html.escape(original), html.escape(original)))


if __name__ == '__main__':
    unittest.main()
