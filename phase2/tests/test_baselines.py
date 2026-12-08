"""Unit tests for the FedProx, FedYogi and FedNova baselines (src/federated/baselines.py).

Run from phase2/:  python -m unittest discover -s tests -v
The FedProx and GAT tests need torch and are skipped without it.
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.federated.baselines import (  # noqa: E402
    FedYogiServer,
    fedavg_aggregate,
    fedavg_weights,
    fednova_aggregate,
)

try:
    import torch
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

SHAPES = [(5, 3), (3,), (2, 2, 2)]


def random_models(rng, k):
    glob = [rng.normal(size=s) for s in SHAPES]
    local = [[g + rng.normal(scale=0.3, size=g.shape) for g in glob] for _ in range(k)]
    sizes = rng.integers(100, 5000, size=k)
    return glob, local, sizes


class TestFedNova(unittest.TestCase):

    def test_equal_steps_is_fedavg(self):
        rng = np.random.default_rng(0)
        for k in (2, 4, 9):
            for tau in (1, 7, 383):
                glob, local, sizes = random_models(rng, k)
                p = fedavg_weights(sizes)
                nova, tau_eff = fednova_aggregate(glob, local, p, [tau] * k)
                avg = fedavg_aggregate(local, p)
                self.assertAlmostEqual(tau_eff, tau, places=9)
                for a, b in zip(nova, avg):
                    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)

    def test_unequal_steps_differs_and_matches_formula(self):
        rng = np.random.default_rng(1)
        glob, local, sizes = random_models(rng, 3)
        p = fedavg_weights(sizes)
        steps = [2, 5, 10]
        nova, tau_eff = fednova_aggregate(glob, local, p, steps)
        self.assertAlmostEqual(tau_eff, float(p @ np.array(steps)), places=12)
        avg = fedavg_aggregate(local, p)
        self.assertGreater(max(np.abs(a - b).max() for a, b in zip(nova, avg)), 1e-3)
        # x - tau_eff * sum_k p_k (x - w_k) / tau_k, written out for tensor 0
        x = glob[0]
        expect = x - tau_eff * sum(pk * (x - w[0]) / t for pk, w, t in zip(p, local, steps))
        np.testing.assert_allclose(nova[0], expect, rtol=0, atol=1e-12)

    def test_zero_steps_rejected(self):
        rng = np.random.default_rng(2)
        glob, local, sizes = random_models(rng, 2)
        with self.assertRaises(ValueError):
            fednova_aggregate(glob, local, fedavg_weights(sizes), [3, 0])


class TestFedYogi(unittest.TestCase):

    def test_one_known_step(self):
        # x = (1, -2); two equal clients at (1.5, -2) and (0.5, -1), so
        # Delta = 0.5 * (0.5, 0) + 0.5 * (-0.5, 1) = (0, 0.5).
        # eta = 0.1, beta1 = 0.9, beta2 = 0.99, tau = 0.01, so v_{-1} = 1e-4.
        #   m = 0.1 * Delta = (0, 0.05)
        #   coord 0: Delta^2 = 0,    sign(1e-4 - 0)    = +1, v = 1e-4
        #   coord 1: Delta^2 = 0.25, sign(1e-4 - 0.25) = -1, v = 1e-4 + 0.01 * 0.25 = 0.0026
        #   x0 = 1 + 0.1 * 0 / (0.01 + 0.01) = 1
        #   x1 = -2 + 0.1 * 0.05 / (sqrt(0.0026) + 0.01) = -1.918019...
        srv = FedYogiServer(server_lr=0.1, beta1=0.9, beta2=0.99, tau=0.01)
        x = [np.array([1.0, -2.0])]
        local = [[np.array([1.5, -2.0])], [np.array([0.5, -1.0])]]
        new = srv.step(x, local, [0.5, 0.5])
        np.testing.assert_allclose(srv.m[0], [0.0, 0.05], rtol=0, atol=1e-15)
        np.testing.assert_allclose(srv.v[0], [1e-4, 0.0026], rtol=0, atol=1e-15)
        expected_x1 = -2.0 + 0.005 / (math.sqrt(0.0026) + 0.01)
        np.testing.assert_allclose(new[0], [1.0, expected_x1], rtol=0, atol=1e-14)
        self.assertAlmostEqual(expected_x1, -1.9180196, places=6)
        self.assertEqual(srv.t, 1)

    def test_sign_rule_shrinks_v_when_delta_small(self):
        # v_{t-1} > Delta^2: Yogi lowers v by (1 - beta2) Delta^2 (Adam would decay it).
        srv = FedYogiServer(server_lr=1.0, beta1=0.0, beta2=0.9, tau=1.0)
        x = [np.array([0.0])]
        srv.step(x, [[np.array([0.5])]], [1.0])      # v = 1 - 0.1 * 0.25 = 0.975
        np.testing.assert_allclose(srv.v[0], [0.975], rtol=0, atol=1e-15)

    def test_zero_update_keeps_global(self):
        rng = np.random.default_rng(3)
        glob = [rng.normal(size=s) for s in SHAPES]
        srv = FedYogiServer()
        new = srv.step(glob, [glob, glob], [0.3, 0.7])
        for a, b in zip(new, glob):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-15)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TestFedProx(unittest.TestCase):

    def _train(self, prox_mu, max_batches=0):
        from src.federated.baselines import local_train
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.SiLU(),
                                    torch.nn.Dropout(0.1), torch.nn.Linear(16, 2))
        g = torch.Generator().manual_seed(1)
        X = torch.randn(96, 6, generator=g)
        Y = torch.randn(96, 2, generator=g)
        ds = torch.utils.data.TensorDataset(X, Y)
        loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True,
                                             generator=torch.Generator().manual_seed(2))
        start = [p.detach().clone() for p in model.parameters()]
        crit = torch.nn.HuberLoss()
        steps = local_train(model, loader, lambda m, xb, yb: crit(m(xb), yb), epochs=2,
                            max_batches=max_batches, prox_mu=prox_mu)
        return model, start, steps

    def test_mu_zero_is_fedavg_bit_for_bit(self):
        plain, _, s1 = self._train(None)          # the FedAvg local loop
        prox0, _, s2 = self._train(0.0)           # FedProx code path with mu = 0
        self.assertEqual(s1, s2)
        self.assertEqual(s1, 12)                  # 2 epochs x 6 batches
        for a, b in zip(plain.state_dict().values(), prox0.state_dict().values()):
            self.assertTrue(torch.equal(a, b))

    def test_positive_mu_stays_closer_to_start(self):
        plain, start, _ = self._train(None)
        prox, _, _ = self._train(10.0)

        def dist(m):
            return sum(((p.detach() - s) ** 2).sum().item() for p, s in zip(m.parameters(), start))

        self.assertLess(dist(prox), dist(plain))

    def test_step_count_respects_batch_cap(self):
        _, _, steps = self._train(None, max_batches=2)
        self.assertEqual(steps, 4)                # 2 epochs x 2 batches


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TestNeighborGAT(unittest.TestCase):

    def test_neighbor_list_matches_dense(self):
        from src.models.stgnn import STGNN, neighbor_list, normalise_adjacency
        torch.manual_seed(0)
        N = 30
        A = (torch.rand(N, N) < 0.2).float()
        A = ((A + A.T) > 0).float()
        A.fill_diagonal_(0)
        A[A.sum(1) == 0, 0] = 1          # every node needs a neighbour
        A = ((A + A.T) > 0).float()
        A.fill_diagonal_(0)
        A[0, 1] = A[1, 0] = 1
        an = normalise_adjacency(A)
        model = STGNN(N, 6, head="taylor", taylor_order=1).eval()
        x = torch.randn(3, 12, N, 6)
        nb = neighbor_list(A)
        y_dense = model(x, A, an)
        y_nb = model(x, nb, an)
        torch.testing.assert_close(y_nb, y_dense, rtol=1e-5, atol=1e-5)
        # and the gradients
        g1 = torch.autograd.grad(y_dense.square().sum(), list(model.parameters()))
        g2 = torch.autograd.grad(model(x, nb, an).square().sum(), list(model.parameters()))
        for a, b in zip(g1, g2):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)

    def test_gat_self_loops_dense_and_neighbor_list_agree(self):
        # a mask with some self-loops already on the diagonal (prepare_pems.py adds
        # them for isolated sensors) must not count the sensor twice
        from src.models.stgnn import DenseGAT, neighbor_list
        torch.manual_seed(1)
        N = 12
        A = (torch.rand(N, N) < 0.3).float()
        A = ((A + A.T) > 0).float()
        A.fill_diagonal_(0)
        A[3, 3] = A[7, 7] = 1.0
        A[5, :] = A[:, 5] = 0.0
        A[5, 5] = 1.0                    # isolated sensor with only a self-loop
        gat = DenseGAT(6, 8).eval()
        x = torch.randn(4, N, 6)
        torch.testing.assert_close(gat(x, neighbor_list(A)), gat(x, A), rtol=1e-5, atol=1e-6)
        # with self-loops the isolated sensor attends only to itself
        torch.testing.assert_close(gat(x, A)[:, 5], gat.lin(x)[:, 5], rtol=1e-5, atol=1e-6)
        # and a sensor's output depends on its own features
        x2 = x.clone()
        x2[:, 0] += 1.0
        self.assertGreater((gat(x2, A)[:, 0] - gat(x, A)[:, 0]).abs().max().item(), 1e-3)


if __name__ == "__main__":
    unittest.main()
