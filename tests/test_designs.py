"""Exact small-population checks for the two-phase estimators and draw accounting."""

from itertools import product
import unittest

import numpy as np

from subsampling.designs import Auxiliary, allocate, distinct_count, proposal, sample_residual_wr
from subsampling.experiment import control_variate


class DesignTests(unittest.TestCase):
    def test_two_phase_design_unbiased_under_misspecification(self):
        y = np.array([[0], [1], [1], [0]], dtype=np.uint8)
        weights = np.array([0.12, 0.18, 0.33, 0.37])
        history = np.array([[0, 1, 1, 0], [0, 0, 1, 0], [0, 1, 1, 1]], dtype=np.uint8)
        aux = Auxiliary.fit(history, [np.arange(4)], weights)
        wrong = aux.with_log_odds(-aux.log_odds, weights)
        distribution = proposal(weights, aux.second_moment)
        expected = (weights @ y).item()
        for index in range(len(y)):
            remaining = np.delete(np.arange(len(y)), index)
            q = distribution[remaining] / distribution[remaining].sum()
            combinations = list(product(range(len(q)), repeat=2))
            first, second = np.array(combinations).T
            ids = remaining[np.column_stack((first, second))]
            picked_q = np.column_stack((q[first], q[second]))
            pilot = np.full((len(ids), 1), index)
            calibration = wrong.pilot(pilot, y[pilot])
            mean, variance = control_variate(y, weights, wrong, pilot, y[pilot], calibration, ids, picked_q)
            prob = q[first] * q[second]
            self.assertAlmostEqual(prob @ mean[:, 0], expected, places=13)
            self.assertAlmostEqual(prob @ variance[:, 0], prob @ (mean[:, 0] - expected)**2, places=13)

    def test_remaining_probabilities_and_reuse(self):
        weights = np.array([0.1, 0.2, 0.3, 0.4])
        pilot = np.array([[0, 3], [1, 2]])
        uniforms = np.array([[0.01, 0.90, 0.99], [0.01, 0.90, 0.99]])
        draws, probability = sample_residual_wr(weights, pilot, uniforms)
        np.testing.assert_array_equal(draws, [[1, 2, 2], [0, 3, 3]])
        np.testing.assert_allclose(probability, [[0.4, 0.6, 0.6], [0.2, 0.8, 0.8]])
        np.testing.assert_array_equal(distinct_count(draws), [2, 2])

    def test_integer_neyman_minimizes_variance_under_caps(self):
        weights = np.array([3., 1., 2.])
        capacity = np.array([2, 5, 8])
        result = allocate(9, weights, capacity)
        eligible = [np.array(n) for n in product(*(range(1, cap + 1) for cap in capacity)) if sum(n) == 9]
        self.assertAlmostEqual((weights**2 / result).sum(),
                               min((weights**2 / n).sum() for n in eligible))


if __name__ == "__main__":
    unittest.main()
