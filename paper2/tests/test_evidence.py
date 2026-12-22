import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paper2_faithfulness import evaluate_ranking
from paper2_evidence import interval
from paper2_conditional import categorical_blocks, replacement_sets
from paper2_interaction import interaction
import pandas as pd


class EvidenceTests(unittest.TestCase):
    def test_ranked_replacement_detects_influential_feature(self):
        x = np.array([1., 0., 0.], dtype=np.float32)
        donors = np.zeros((4, 3), dtype=np.float32)
        rows = evaluate_ranking(x, np.array([1., 0., 0.]), donors,
                                lambda z: z[:, 0], [1], np.random.default_rng(1))
        results = {r["selection"]: r["mean_absolute_change"] for r in rows}
        self.assertEqual(results["top"], 1.)
        self.assertEqual(results["bottom"], 0.)
        self.assertLess(results["random"], results["top"])

    def test_duplicate_group_bootstrap(self):
        result = interval([1., 1., 0.], np.random.default_rng(1), 100, ["a", "a", "b"])
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["n_clusters"], 2)
        self.assertAlmostEqual(result["mean"], 2 / 3)
        single = interval([1., 1.], np.random.default_rng(1), 100, ["a", "a"])
        self.assertTrue(np.isnan(single["low"]))

    def test_grouped_replacement_preserves_one_hot(self):
        pool = np.array([[1., 0., 2., 1.], [0., 1., 3., 2.], [1., 0., 4., 3.]])
        blocks = categorical_blocks(["proto__a", "proto__b", "x", "y"], pool)
        batches = list(replacement_sets(pool[0], np.array([2., 1., 0., 0.]), pool,
                       np.ones(4), 1, 2, 2, np.random.default_rng(1), blocks))
        for _, _, replaced, _, _ in batches:
            np.testing.assert_allclose(replaced[:, :2].sum(axis=1), 1)

    def test_identical_split_interaction_is_zero(self):
        frame = pd.DataFrame({"group": [1, 2, 3], "delta": [.2, .4, -.1]})
        result = interaction(frame, frame, np.random.default_rng(2), 100)
        self.assertAlmostEqual(result["effect"], 0)
        self.assertAlmostEqual(result["low"], 0)
        self.assertAlmostEqual(result["high"], 0)


if __name__ == "__main__":
    unittest.main()
