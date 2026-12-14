"""Statistical safeguards for repeated synthetic inputs and paired missingness."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from revision_statistics import repeated_input_summary, paired_repeated_input


class RepeatedInputTests(unittest.TestCase):
    def test_repeats_are_one_cluster(self):
        r = repeated_input_summary([1, 1, None, 0], ['same', 'same', 'missing', 'other'], replicates=1000)
        self.assertEqual(r['n_input_clusters_total'], 3)
        self.assertEqual(r['n_input_clusters_assessable'], 2)
        self.assertEqual(r['n_outputs_assessable'], 3)
        self.assertAlmostEqual(r['output_weighted_mean'], 2/3)

    def test_one_cluster_is_not_four_independent_effects(self):
        r = paired_repeated_input(dict.fromkeys(range(4), 0), dict.fromkeys(range(4), 1),
                                  dict.fromkeys(range(4), 'repeated'), replicates=1000)
        self.assertEqual(r['n_input_clusters_assessable'], 1)
        self.assertEqual(r['cluster_signflip_p'], 1)

    def test_missing_pairs_do_not_become_negative(self):
        r = paired_repeated_input({'a':None, 'b':0}, {'a':1, 'b':1}, {'a':'a', 'b':'b'}, replicates=1000)
        self.assertEqual(r['n_outputs_assessable'], 1)
        self.assertEqual(r['output_weighted_mean'], 1)

    def test_case_keys_must_match(self):
        with self.assertRaises(ValueError):
            paired_repeated_input({'a':0}, {'b':1}, {'a':'a'})


if __name__ == '__main__':
    unittest.main()
