import unittest

from src.tasks.rfc_bench import evaluate_diagnosis as diagnosis


class DiagnosisTests(unittest.TestCase):
    def test_only_an_unambiguous_terminal_type_is_a_prediction(self):
        self.assertEqual(diagnosis.parse_category('A numerical relation is unchanged.\nTYPE: FLIPPING'), 'flipping')
        for text in ('flipping', 'TYPE: FLIPPING or NUMERICAL', 'TYPE: UNKNOWN',
                     'TYPE: CAUSAL\nTYPE: FLIPPING', 'TYPE: FLIPPING then an explanation'):
            self.assertIsNone(diagnosis.parse_category(text))

    def test_metadata_and_category_bearing_ids_never_enter_the_prompt(self):
        item = {'original': 'Revenue rose 5%.', 'perturbed': 'Revenue fell 5%.',
                'category': 'SECRET_CATEGORY', 'ticker': 'SECRET_TICKER', 'pair_id': 'SECRET_ID'}
        messages = diagnosis.messages(item)
        self.assertNotIn('SECRET', str(messages))
        self.assertEqual(messages[1]['content'], 'ORIGINAL:\nRevenue rose 5%.\n\nEDITED:\nRevenue fell 5%.')

    def test_invalid_predictions_remain_in_denominators_and_confusion(self):
        rows = [{'category': 'flipping', 'pred': 'flipping'},
                {'category': 'numerical', 'pred': 'flipping'},
                {'category': 'sentiment', 'pred': None}]
        result = diagnosis.metrics(rows)
        self.assertEqual((result['pairs'], result['n_valid'], result['invalid']), (3, 2, 1))
        self.assertEqual(result['acc'], .5)
        self.assertEqual(result['all_pair_accuracy'], 1 / 3)
        self.assertAlmostEqual(result['macro_f1'], 1 / 6)
        self.assertEqual(result['confusion']['counts'], [[1, 0, 0, 0, 0], [1, 0, 0, 0, 0],
                                                        [0, 0, 0, 0, 1], [0, 0, 0, 0, 0]])


if __name__ == '__main__':
    unittest.main()
