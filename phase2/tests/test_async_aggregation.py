"""Unit tests for buffered / staleness-weighted async aggregation.

Run from phase2/:  python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.federated.sim_intermittency import ClientDelays  # noqa: E402
from src.federated.strategy_buffered_async import (  # noqa: E402
    BUFFERED,
    STALENESS,
    BufferedAsyncAggregator,
    ClientUpdate,
    async_server_lr,
    run_async,
)
from src.federated.traffic_aggregation import (  # noqa: E402
    R,
    aggregation_weights,
    async_weight_fn,
)

K = 4
ROUNDS = 6
SHAPES = [(5, 3), (3,), (2, 2, 2)]   # a few parameter tensors of different shapes


def make_clients(seed=0):
    """Per-client targets and sizes; local training pulls each tensor toward its target."""
    rng = np.random.default_rng(seed)
    targets = [[rng.normal(size=s) for s in SHAPES] for _ in range(K)]
    sizes = [int(x) for x in rng.integers(100, 5000, size=K)]
    return targets, sizes


def make_train(targets, sizes, seed=1):
    """Stochastic local training. It draws from a shared RNG, so two runs only agree
    if clients are trained in the same order from the same globals."""
    rng = np.random.default_rng(seed)

    def train(c, params):
        out = []
        for p, t in zip(params, targets[c]):
            for _ in range(3):
                noise = rng.normal(scale=0.05, size=p.shape)
                p = p - 0.3 * (p - t) + noise
            out.append(p)
        return out, sizes[c]

    return train


def init_params(seed=2):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=s) for s in SHAPES]


def sync_fedavg(params, train, sizes, rounds):
    """Reference synchronous FedAvg, written out independently of the aggregator."""
    g = [p.copy() for p in params]
    for _ in range(rounds):
        local, n = [], []
        for c in range(K):
            p, nk = train(c, [x.copy() for x in g])
            local.append(p)
            n.append(nk)
        n = np.array(n, dtype=float)
        w = n / n.sum()
        g = [np.sum([w[c] * local[c][i] for c in range(K)], axis=0) for i in range(len(g))]
    return g


def sync_traffic(params, train, Z, coef, floor, rounds):
    """Reference synchronous traffic-aware aggregation (R = 0 for every client)."""
    g = [p.copy() for p in params]
    for _ in range(rounds):
        local, n = [], []
        for c in range(K):
            p, nk = train(c, [x.copy() for x in g])
            local.append(p)
            n.append(nk)
        w, _ = aggregation_weights(Z, n, coef, floor)
        g = [np.sum([w[c] * local[c][i] for c in range(K)], axis=0) for i in range(len(g))]
    return g


def run_async_case(mode, duration, buffer_size=K, rounds=ROUNDS, weight_fn=None, alpha=0.5,
                   seed=0):
    targets, sizes = make_clients(seed)
    agg = BufferedAsyncAggregator(mode=mode, buffer_size=buffer_size, staleness_alpha=alpha,
                                  weight_fn=weight_fn)
    agg.initialise(init_params())
    log = run_async(agg, K, rounds * K, duration, make_train(targets, sizes))
    return agg, log


class TestSyncEquivalence(unittest.TestCase):

    def test_zero_delay_full_buffer_is_sync_fedavg_exactly(self):
        targets, sizes = make_clients()
        ref = sync_fedavg(init_params(), make_train(targets, sizes), sizes, ROUNDS)
        delays = {
            "zero": ClientDelays(K, zero=True),
            "equal": ClientDelays(K, spread=0.0, jitter=0.0),
        }
        for mode in (BUFFERED, STALENESS):
            for name, d in delays.items():
                with self.subTest(mode=mode, delays=name):
                    agg, log = run_async_case(mode, d)
                    for a, b in zip(agg.get_global(), ref):
                        self.assertTrue(np.array_equal(a, b), f"{mode}/{name} differs from FedAvg")
                    self.assertEqual(agg.n_aggregations, ROUNDS)
                    self.assertEqual(agg.n_updates_applied, ROUNDS * K)
                    self.assertEqual(max(agg.staleness_log), 0)
                    for e in agg.aggregation_log:
                        self.assertEqual(e["clients"], list(range(K)))
                        self.assertEqual(e["discount"], [1.0] * K)

    def test_zero_delay_full_buffer_is_sync_traffic(self):
        rng = np.random.default_rng(5)
        targets, sizes = make_clients()
        Z = rng.uniform(1.0, 100.0, size=(K, 6))
        Z[:, R] = 0.0                     # sync: every district covers the same period
        coef = rng.uniform(0.1, 1.5, size=6)
        floor = 0.1
        ref = sync_traffic(init_params(), make_train(targets, sizes), Z, coef, floor, ROUNDS)
        Z_async = Z.copy()
        Z_async[:, R] = 99.0              # must be overwritten by staleness (all 0 here)
        for mode in (BUFFERED, STALENESS):
            with self.subTest(mode=mode):
                agg, _ = run_async_case(mode, ClientDelays(K, zero=True),
                                        weight_fn=async_weight_fn(Z_async, coef, floor))
                for a, b in zip(agg.get_global(), ref):
                    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)


class TestStalenessWeight(unittest.TestCase):

    def _weight(self, alpha, version, base):
        agg = BufferedAsyncAggregator(mode=STALENESS, staleness_alpha=alpha)
        agg.version = version
        return agg._staleness_weight(ClientUpdate(0, [], 1, base))

    def test_staleness_zero_gives_weight_one(self):
        for alpha in (0.0, 0.1, 0.5, 1.0, 2.7):
            for v in (0, 1, 7, 100):
                self.assertEqual(self._weight(alpha, v, v), 1.0)

    def test_staler_updates_get_strictly_less_weight(self):
        for alpha in (0.1, 0.5, 1.0, 2.0):
            w = [self._weight(alpha, 30, 30 - s) for s in range(30)]
            self.assertTrue(all(a > b for a, b in zip(w, w[1:])), (alpha, w))
            np.testing.assert_allclose(w, (1.0 + np.arange(30)) ** -alpha, rtol=1e-15)

    def test_staler_update_gets_less_weight_in_an_aggregation(self):
        # Equal-size updates with staleness 0, 1, 3: final weights strictly decrease
        # in staleness mode, and are equal in buffered mode.
        for mode in (STALENESS, BUFFERED):
            # version is set by hand (no stored globals), so no rebasing; weights only
            agg = BufferedAsyncAggregator(mode=mode, buffer_size=3, staleness_alpha=0.5,
                                          rebase=False)
            agg.initialise([np.zeros(2)])
            agg.version = 3
            for c, base in enumerate((3, 2, 0)):
                agg.submit(ClientUpdate(c, [np.full(2, float(c))], 100, base))
            e = agg.aggregation_log[-1]
            self.assertEqual(e["staleness"], [0, 1, 3])
            w = e["weights"]
            self.assertAlmostEqual(sum(w), 1.0, places=15)
            if mode == STALENESS:
                self.assertGreater(w[0], w[1])
                self.assertGreater(w[1], w[2])
                expect = np.array([1.0, 2 ** -0.5, 4 ** -0.5])
                np.testing.assert_allclose(w, expect / expect.sum(), rtol=1e-15)
            else:
                np.testing.assert_allclose(w, 1 / 3, rtol=1e-15)

    def test_stale_update_is_rebased_not_overwriting(self):
        # Buffer 1. A and B both start from g0 = 0. A (+1) lands first -> g1 = 1.
        # B (+2, staleness 1) is rebased to 2 + (g1 - g0) = 3, so A's step is kept.
        for rebase, expect in ((True, 3.0), (False, 2.0)):
            agg = BufferedAsyncAggregator(mode=BUFFERED, buffer_size=1, rebase=rebase)
            agg.initialise([np.zeros(3)])
            agg.submit(ClientUpdate(0, [np.full(3, 1.0)], 10, 0))
            agg.submit(ClientUpdate(1, [np.full(3, 2.0)], 10, 0))
            np.testing.assert_array_equal(agg.get_global()[0], expect)
        # Same with buffer 2 and an equal-weight mix of a fresh and a stale update:
        # g_new = g + mean of the two deltas.
        agg = BufferedAsyncAggregator(mode=BUFFERED, buffer_size=2)
        agg.initialise([np.zeros(2)])
        agg.submit(ClientUpdate(0, [np.full(2, 4.0)], 10, 0))
        agg.submit(ClientUpdate(1, [np.full(2, 2.0)], 10, 0))      # g1 = 3
        agg.submit(ClientUpdate(2, [np.full(2, 5.0)], 10, 1))      # delta +2 from g1
        agg.submit(ClientUpdate(3, [np.full(2, 1.0)], 10, 0))      # delta +1 from g0
        np.testing.assert_allclose(agg.get_global()[0], 3.0 + (2.0 + 1.0) / 2)

    def test_traffic_recency_uses_staleness(self):
        # Only delta (the recency term) is on: the fresher update gets more weight.
        Z = np.ones((2, 6))
        wf = async_weight_fn(Z, coef=[0, 0, 0, 1, 0, 0], floor=0.0)
        buf = [ClientUpdate(0, [], 10, 0), ClientUpdate(1, [], 10, 0)]
        w, extra = wf(buf, [2, 0])
        self.assertGreater(w[1], w[0])
        self.assertEqual(w[0], 0.0)
        # -s min-max normalised: (2 - s) / (2 + eps)
        np.testing.assert_allclose(np.asarray(extra["normalized"])[:, R], [0.0, 1.0], atol=1e-8)
        w, _ = wf(buf, [0, 0])            # equal staleness: recency drops out
        np.testing.assert_allclose(w, 0.5)


class TestScheduler(unittest.TestCase):

    def test_budget_and_logs(self):
        for buffer_size, n_agg in ((2, ROUNDS * K // 2), (3, -(-ROUNDS * K // 3)), (K, ROUNDS)):
            with self.subTest(buffer_size=buffer_size):
                d = ClientDelays(K, seed=0, spread=0.5, jitter=0.2)
                agg, log = run_async_case(BUFFERED, d, buffer_size=buffer_size)
                self.assertEqual(len(log), ROUNDS * K)
                self.assertEqual(agg.n_updates_applied, ROUNDS * K)
                self.assertEqual(agg.n_aggregations, n_agg)
                self.assertEqual(sum(len(e["clients"]) for e in agg.aggregation_log), ROUNDS * K)
                times = [u["time"] for u in log]
                self.assertEqual(times, sorted(times))
                self.assertEqual([u["staleness"] for u in log], agg.staleness_log)
                for u in log:
                    e = agg.aggregation_log[u["aggregation"]]
                    self.assertIn(u["client"], e["clients"])
                    self.assertEqual(u["staleness"], e["from_version"] - u["base_version"])
                self.assertGreater(max(agg.staleness_log), 0)   # unequal speeds -> staleness

    def test_delays_are_seeded(self):
        a = [ClientDelays(K, seed=3)(c % K) for c in range(12)]
        b = [ClientDelays(K, seed=3)(c % K) for c in range(12)]
        c = [ClientDelays(K, seed=4)(c % K) for c in range(12)]
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertAlmostEqual(float(ClientDelays(K, seed=3).base.mean()), 1.0, places=12)
        self.assertEqual([ClientDelays(K, spread=0, jitter=0)(c) for c in range(K)], [1.0] * K)


class TestNineClientStability(unittest.TestCase):
    """Regression test for the v8 async divergence on 9 districts.

    9 clients with heterogeneous optima, the runner's delay model (ClientDelays,
    spread 0.5, jitter 0.2) and buffer 2, so staleness is real (mean 3.56, max 9 at
    seed 0, the same as the 9-district runs on Nibi). Local training takes a client
    97% of the way to its own optimum, as a full local epoch roughly does. Same
    budget as sync: 5 rounds x 9 updates.
    """

    N_CLIENTS, ROUNDS, BUFFER = 9, 5, 2
    SHAPES = [(20,), (4, 5)]

    def setUp(self):
        rng = np.random.default_rng(0)
        self.targets = [[rng.normal(size=s) for s in self.SHAPES] for _ in range(self.N_CLIENTS)]
        self.sizes = [int(x) for x in rng.integers(1000, 5000, size=self.N_CLIENTS)]
        self.init = [np.full(s, 5.0) for s in self.SHAPES]

    def train(self, c, params):
        return [p + 0.97 * (t - p) for p, t in zip(params, self.targets[c])], self.sizes[c]

    def loss(self, g):
        return float(np.mean([sum(((a - t) ** 2).sum() for a, t in zip(g, tgt))
                              for tgt in self.targets]))

    def simulate(self, mode, buffer_size, server_lr, delays):
        agg = BufferedAsyncAggregator(mode=mode, buffer_size=buffer_size, server_lr=server_lr)
        agg.initialise(self.init)
        run_async(agg, self.N_CLIENTS, self.ROUNDS * self.N_CLIENTS, delays, self.train)
        return self.loss(agg.get_global()), agg.summary()

    def sync_loss(self):
        loss, _ = self.simulate(BUFFERED, self.N_CLIENTS, 1.0, ClientDelays(self.N_CLIENTS, zero=True))
        return loss

    def test_default_server_lr_stays_within_2x_of_sync(self):
        sync = self.sync_loss()
        lr = async_server_lr(None, self.BUFFER, self.N_CLIENTS)
        self.assertAlmostEqual(lr, 2 / 18)
        for seed in range(5):
            delays = ClientDelays(self.N_CLIENTS, seed=seed, spread=0.5, jitter=0.2)
            for mode in (BUFFERED, STALENESS):
                with self.subTest(mode=mode, seed=seed):
                    loss, s = self.simulate(mode, self.BUFFER, lr, delays)
                    self.assertGreater(s["mean_staleness"], 2.0)
                    self.assertLess(loss, 2 * sync, f"{mode} seed {seed}: {loss:.1f} vs sync {sync:.1f}")
        _, s = self.simulate(BUFFERED, self.BUFFER, lr,
                        ClientDelays(self.N_CLIENTS, seed=0, spread=0.5, jitter=0.2))
        self.assertAlmostEqual(s["mean_staleness"], 3.56, places=2)
        self.assertEqual(s["max_staleness"], 9)

    def test_v8_undamped_server_step_diverges(self):
        # documents the bug: server lr 1 (the v8 runner) ends far above sync
        sync = self.sync_loss()
        delays = ClientDelays(self.N_CLIENTS, seed=0, spread=0.5, jitter=0.2)
        for mode in (BUFFERED, STALENESS):
            loss, _ = self.simulate(mode, self.BUFFER, 1.0, delays)
            self.assertGreater(loss, 100 * sync, mode)

    def test_default_is_one_with_a_full_buffer_cap(self):
        self.assertEqual(async_server_lr(None, 9, 9), 0.5)
        self.assertEqual(async_server_lr(None, 40, 9), 1.0)
        self.assertEqual(async_server_lr(0.3, 2, 9), 0.3)


if __name__ == "__main__":
    unittest.main()
