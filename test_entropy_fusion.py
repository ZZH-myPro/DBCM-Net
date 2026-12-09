import unittest

import numpy as np

from ensemble import FUSION_SETTINGS, entropy_weighted_fusion, validate_saved_fusion


class EntropyFusionTests(unittest.TestCase):
    def test_known_binary_boundary_weights_and_probabilities(self):
        mean = [[1, 0], [.5, .5], [1, 0], [0, 1]]
        meta = [[.5, .5], [0, 1], [0, 1], [0, 1]]
        combined, weights, entropies = entropy_weighted_fusion(mean, meta)
        np.testing.assert_allclose(weights, [[2 / 3, 1 / 3], [1 / 3, 2 / 3], [.5, .5], [.5, .5]])
        np.testing.assert_allclose(combined, [[5 / 6, 1 / 6], [1 / 6, 5 / 6], [.5, .5], [0, 1]])
        np.testing.assert_allclose(entropies, [[0, np.log(2)], [np.log(2), 0], [0, 0], [0, 0]])
        self.assertTrue(np.isfinite(combined).all())
        self.assertTrue(np.isfinite(entropies).all())

    def test_weights_are_record_specific_and_favor_the_lower_entropy(self):
        mean = np.array([[.99, .01], [.4, .6], [.2, .8]])
        meta = np.array([[.4, .6], [.01, .99], [.2, .8]])
        combined, weights, entropies = entropy_weighted_fusion(mean, meta)
        self.assertGreater(weights[0, 0], weights[0, 1])
        self.assertLess(weights[1, 0], weights[1, 1])
        np.testing.assert_allclose(weights[2], [.5, .5])
        np.testing.assert_allclose(combined.sum(1), 1)
        np.testing.assert_allclose(weights.sum(1), 1)
        np.testing.assert_allclose(weights[:, 0] / weights[:, 1], np.exp(entropies[:, 1] - entropies[:, 0]))
        self.assertTrue(np.all((combined >= 0) & (combined <= 1)))

    def test_random_normalized_probabilities_and_symmetry(self):
        rng = np.random.RandomState(42)
        mean, meta = rng.dirichlet([.1, .1], 1000), rng.dirichlet([.1, .1], 1000)
        combined, weights, _ = entropy_weighted_fusion(mean, meta)
        swapped, reversed_weights, _ = entropy_weighted_fusion(meta, mean)
        np.testing.assert_allclose(combined, swapped, atol=1e-14)
        np.testing.assert_allclose(weights, reversed_weights[:, ::-1], atol=1e-14)
        self.assertTrue(np.all(weights >= 1 / 3 - 1e-14))
        self.assertTrue(np.all(weights <= 2 / 3 + 1e-14))
        np.testing.assert_allclose(combined.sum(1), 1)

    def test_invalid_probabilities_and_shapes_are_rejected(self):
        for invalid in ([[0, 0]], [[.8, .8]], [[-.1, 1.1]], [[np.nan, .5]],
                        [[np.inf, 0]], [[.2, .3, .5]], [], [.5, .5]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                entropy_weighted_fusion(invalid, [[.5, .5]])
        with self.assertRaisesRegex(ValueError, "shapes"):
            entropy_weighted_fusion([[.5, .5], [.4, .6]], [[.5, .5]])

    def test_old_combined_thresholds_are_rejected_but_new_metadata_is_accepted(self):
        for saved in ({"ensemble_mode": "combined"},
                      {"ensemble_mode": "combined", "fusion_weights_meta_mean": [.5, .5]},
                      {"ensemble_mode": "combined", "probability_fusion": dict(FUSION_SETTINGS, temperature=2)}):
            with self.subTest(saved=saved), self.assertRaisesRegex(ValueError, "inner validation"):
                validate_saved_fusion(saved)
        validate_saved_fusion({"ensemble_mode": "combined", "probability_fusion": FUSION_SETTINGS.copy()})
        validate_saved_fusion({"ensemble_mode": "mean"})
        validate_saved_fusion({"ensemble_mode": "meta"})


if __name__ == "__main__":
    unittest.main()
