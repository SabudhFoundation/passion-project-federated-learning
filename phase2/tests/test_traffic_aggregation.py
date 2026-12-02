"""Unit tests for the traffic-aware aggregation weights.

Run from phase2/:  python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.windowing import LazyWindows, Scaler  # noqa: E402
from src.federated.traffic_aggregation import (  # noqa: E402
    MU, PHI, PSI, R, SIGMA, V,
    aggregation_weights,
    client_metrics,
    metric_matrix,
)

FLOORS = (0.0, 0.1, 0.5, 1.0)


def random_case(rng, k=4):
    Z = rng.uniform(0.5, 100.0, size=(k, 6))
    sizes = rng.integers(100, 5000, size=k)
    coef = rng.uniform(0.1, 1.5, size=6)
    return Z, sizes, coef


class TestAggregationWeights(unittest.TestCase):

    def test_identical_clients_get_equal_weights(self):
        row = [1200, 210.0, 95.0, 0.0, 14.0, 20.0]
        Z = np.array([row] * 4)
        sizes = [1200] * 4
        rng = np.random.default_rng(0)
        for floor in FLOORS:
            for coef in ([1.0] * 6, rng.uniform(0.1, 1.5, 6)):
                w, parts = aggregation_weights(Z, sizes, coef, floor)
                np.testing.assert_allclose(w, 0.25, rtol=0, atol=1e-15)
                np.testing.assert_allclose(parts["traffic"], 0.25, rtol=0, atol=1e-15)

    def test_weights_sum_to_one(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            Z, sizes, coef = random_case(rng, k=int(rng.integers(2, 9)))
            floor = float(rng.uniform(0, 1))
            w, parts = aggregation_weights(Z, sizes, coef, floor)
            self.assertAlmostEqual(w.sum(), 1.0, places=12)
            self.assertAlmostEqual(parts["traffic"].sum(), 1.0, places=12)
            self.assertTrue((w >= 0).all())

    def test_floor_one_is_fedavg_exactly(self):
        rng = np.random.default_rng(2)
        for _ in range(50):
            Z, sizes, coef = random_case(rng)
            w, _ = aggregation_weights(Z, sizes, coef, floor=1.0)
            s = np.array(sizes, dtype=float)
            fedavg = s / s.sum()              # the runner's FedAvg expression
            self.assertTrue(np.array_equal(w, fedavg), (w, fedavg))

    def test_worst_client_still_gets_weight_with_floor(self):
        # Client 0 is the lowest on every normalised term: fewest windows, lowest
        # mean, std, Phi and Psi, and the stalest data (largest R, which is inverted).
        Z = np.array([
            [100, 50.0, 10.0, 30.0, 1.0, 2.0],
            [900, 150.0, 40.0, 0.0, 6.0, 9.0],
            [500, 300.0, 80.0, 10.0, 12.0, 15.0],
            [700, 220.0, 60.0, 5.0, 9.0, 11.0],
        ])
        sizes = Z[:, V]
        w0, parts = aggregation_weights(Z, sizes, [1.0] * 6, floor=0.0)
        self.assertEqual(parts["score"][0], 0.0)
        self.assertEqual(w0[0], 0.0)          # without a floor the paper's rule zeroes it
        for floor in (0.01, 0.1, 0.5):
            w, _ = aggregation_weights(Z, sizes, [1.0] * 6, floor=floor)
            self.assertGreater(w[0], 0.0)
            self.assertAlmostEqual(w[0], floor * sizes[0] / sizes.sum(), places=15)

    def test_constant_recency_normalises_to_zero(self):
        rng = np.random.default_rng(3)
        Z, sizes, coef = random_case(rng)
        Z[:, R] = 0.0
        _, parts = aggregation_weights(Z, sizes, coef, 0.1)
        np.testing.assert_array_equal(parts["normalized"][:, R], 0.0)

    def test_recency_is_inverted(self):
        Z = np.ones((3, 6))
        Z[:, R] = [0.0, 5.0, 10.0]           # client 0 is freshest
        _, parts = aggregation_weights(Z, [1, 1, 1], [0, 0, 0, 1, 0, 0], 0.0)
        self.assertGreater(parts["traffic"][0], parts["traffic"][1])
        self.assertEqual(parts["traffic"][2], 0.0)

    def test_coef_pairing_follows_eq14(self):
        # beta multiplies sigma, gamma multiplies mu.
        Z = np.ones((2, 6))
        Z[:, SIGMA] = [0.0, 1.0]
        Z[:, MU] = [1.0, 0.0]
        _, beta_only = aggregation_weights(Z, [1, 1], [0, 1, 0, 0, 0, 0], 0.0)
        _, gamma_only = aggregation_weights(Z, [1, 1], [0, 0, 1, 0, 0, 0], 0.0)
        np.testing.assert_allclose(beta_only["traffic"], [0.0, 1.0])
        np.testing.assert_allclose(gamma_only["traffic"], [1.0, 0.0])

    def test_penalize_instability_flips_sigma_and_psi(self):
        # client 2 is the most variable (highest sigma and Psi), client 0 the most stable
        Z = np.ones((3, 6))
        Z[:, SIGMA] = [10.0, 20.0, 40.0]
        Z[:, PSI] = [1.0, 3.0, 5.0]
        Z[:, MU] = [5.0, 1.0, 9.0]
        sizes = [1, 1, 1]
        coef = [0, 1, 0, 0, 0, 1]               # beta and eta only
        _, plain = aggregation_weights(Z, sizes, coef, 0.0)
        _, pen = aggregation_weights(Z, sizes, coef, 0.0, penalize_instability=True)
        self.assertEqual(int(np.argmax(plain["traffic"])), 2)   # Eq. 14 rewards instability
        self.assertEqual(int(np.argmax(pen["traffic"])), 0)     # the flag penalises it
        np.testing.assert_allclose(pen["normalized"][:, [SIGMA, PSI]],
                                   1.0 - plain["normalized"][:, [SIGMA, PSI]])
        np.testing.assert_array_equal(pen["normalized"][:, MU], plain["normalized"][:, MU])
        self.assertAlmostEqual(pen["traffic"].sum(), 1.0, places=12)
        # identical clients still get equal weights
        w, _ = aggregation_weights(np.ones((4, 6)), [5] * 4, [1.0] * 6, 0.1,
                                   penalize_instability=True)
        np.testing.assert_allclose(w, 0.25, rtol=0, atol=1e-15)

    def test_bad_inputs_raise(self):
        Z = np.ones((2, 6))
        with self.assertRaises(ValueError):
            aggregation_weights(Z, [1, 1], [1, 1, 1], 0.1)
        with self.assertRaises(ValueError):
            aggregation_weights(Z, [1, 1], [1, 1, 1, 1, 1, -1], 0.1)
        with self.assertRaises(ValueError):
            aggregation_weights(Z, [1, 1], [1] * 6, 1.5)


class TestClientMetrics(unittest.TestCase):

    def test_metrics_in_vehicle_units(self):
        # one sensor, flow 10, 20, 15, 25, 30 vehicles, stored z-scored
        flow = np.array([10.0, 20.0, 15.0, 25.0, 30.0])
        scaler = Scaler(mean=20.0, std=5.0)
        tensor = np.zeros((5, 1, 2), dtype=np.float32)
        tensor[:, 0, 0] = scaler.transform(flow)
        lw = LazyWindows(tensor, np.arange(2), lookback=2, horizon=2, target_channel=0)

        m = client_metrics(lw, scaler)
        step = np.diff(flow)                  # 10, -5, 10, 5
        self.assertEqual(m["V"], 2.0)
        self.assertAlmostEqual(m["mu"], flow.mean(), places=5)
        self.assertAlmostEqual(m["sigma"], flow.std(), places=5)
        self.assertAlmostEqual(m["phi"], np.abs(step).mean(), places=5)
        self.assertAlmostEqual(m["psi"], step.std(), places=5)
        self.assertEqual(m["t_max"], 4)

    def test_recency_from_t_max(self):
        Z = metric_matrix([
            {"V": 1, "mu": 1, "sigma": 1, "t_max": 99, "phi": 1, "psi": 1},
            {"V": 1, "mu": 1, "sigma": 1, "t_max": 90, "phi": 1, "psi": 1},
        ])
        np.testing.assert_array_equal(Z[:, R], [0, 9])
        np.testing.assert_array_equal(Z[:, [V, MU, PHI, PSI]], 1)


# Coefficient position (alpha..eta) -> the metric column it multiplies in Eq. 14.
COEF_TO_COL = (V, SIGMA, MU, R, PHI, PSI)


class TestSignedAggregation(unittest.TestCase):

    def test_zero_coefficients_give_fedavg(self):
        rng = np.random.default_rng(10)
        for _ in range(100):
            k = int(rng.integers(2, 10))
            Z, sizes, _ = random_case(rng, k)
            p = np.array(sizes, dtype=float) / np.sum(sizes)
            for floor in FLOORS:
                for temp in (0.1, 1.0, 5.0):
                    w, parts = aggregation_weights(Z, sizes, [0.0] * 6, floor,
                                                   signed=True, temperature=temp)
                    np.testing.assert_allclose(parts["traffic"], p, rtol=0, atol=1e-15)
                    np.testing.assert_allclose(w, p, rtol=0, atol=1e-15)

    def test_flipping_a_sign_reverses_the_ranking(self):
        rng = np.random.default_rng(11)
        sizes = [1000] * 6                        # equal sizes: FedAvg adds no tilt
        for trial in range(50):
            Z, _, _ = random_case(rng, k=6)
            j = trial % 6
            col = COEF_TO_COL[j]
            if col == R:
                Z[:, R] = rng.permutation(50)[:6]   # distinct recency values (no ties)
            c = float(rng.uniform(0.2, 1.5))
            coef = np.zeros(6)
            coef[j] = c
            w_pos, _ = aggregation_weights(Z, sizes, coef, 0.1, signed=True)
            w_neg, _ = aggregation_weights(Z, sizes, -coef, 0.1, signed=True)
            # the client ranking by weight follows the metric one way, then the other
            order_pos = np.argsort(w_pos, kind="stable")
            order_neg = np.argsort(w_neg, kind="stable")
            np.testing.assert_array_equal(order_pos, order_neg[::-1])
            zn = np.argsort(-Z[:, R] if col == R else Z[:, col], kind="stable")
            np.testing.assert_array_equal(order_pos, zn)

    def test_flipping_a_sign_reverses_its_effect_with_other_terms(self):
        # log traffic weight = score / T + log p_k - const, and score is linear in
        # each coefficient, so metric j moves client a against client b by
        # +c_j (z_aj - z_bj) / T and -c_j (z_aj - z_bj) / T after the flip.
        rng = np.random.default_rng(12)
        for trial in range(100):
            Z, sizes, _ = random_case(rng, k=5)
            coef = rng.uniform(-1.5, 1.5, size=6)
            j = trial % 6
            temp = float(rng.uniform(0.3, 3.0))
            base = coef.copy()
            base[j] = 0.0
            flip = coef.copy()
            flip[j] = -coef[j]

            def log_ratio(cf):
                _, parts = aggregation_weights(Z, sizes, cf, 0.0, signed=True, temperature=temp)
                t = np.log(parts["traffic"])
                return t - t[0]

            effect_pos = log_ratio(coef) - log_ratio(base)
            effect_neg = log_ratio(flip) - log_ratio(base)
            np.testing.assert_allclose(effect_neg, -effect_pos, rtol=0, atol=1e-9)

    def test_weights_sum_to_one_and_stay_above_floor(self):
        rng = np.random.default_rng(13)
        for _ in range(300):
            k = int(rng.integers(2, 10))
            Z, sizes, _ = random_case(rng, k)
            coef = rng.uniform(-1.5, 1.5, size=6) * float(rng.choice([1, 10, 200]))
            floor = float(rng.choice([0.0, 0.05, 0.1, 0.5, 1.0, rng.uniform(0, 1)]))
            temp = float(rng.choice([0.01, 0.1, 1.0, 10.0]))
            pen = bool(rng.integers(0, 2))
            w, parts = aggregation_weights(Z, sizes, coef, floor, signed=True,
                                           temperature=temp, penalize_instability=pen)
            p = np.array(sizes, dtype=float) / np.sum(sizes)
            self.assertTrue(np.isfinite(w).all())
            self.assertAlmostEqual(w.sum(), 1.0, places=12)
            self.assertAlmostEqual(parts["traffic"].sum(), 1.0, places=12)
            self.assertTrue((w >= floor * p - 1e-15).all(), (w, floor * p))

    def test_negative_coef_needs_signed(self):
        Z = np.random.default_rng(14).uniform(1, 10, size=(4, 6))
        with self.assertRaises(ValueError):
            aggregation_weights(Z, [100] * 4, [1, -1, 1, 1, 1, 1], 0.1)
        with self.assertRaises(ValueError):
            aggregation_weights(Z, [100] * 4, [1] * 6, 0.1, signed=True, temperature=0.0)

    def test_unsigned_path_unchanged_by_new_arguments(self):
        rng = np.random.default_rng(15)
        for _ in range(50):
            Z, sizes, coef = random_case(rng)
            a, _ = aggregation_weights(Z, sizes, coef, 0.1)
            b, _ = aggregation_weights(Z, sizes, coef, 0.1, signed=False, temperature=7.0)
            self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()
