"""Unit tests for scripts/prepare_pems.py on a tiny fake road network.

Run from phase2/:  python -m unittest discover -s tests -v
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PHASE2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE2))
sys.path.insert(0, str(PHASE2 / "scripts"))

import prepare_pems as pp  # noqa: E402
from src.data.district_data import (  # noqa: E402
    find_district_dirs,
    load_district,
    normalise_adjacency,
    prepare_all_districts,
)
from src.data.windowing import chronological_split  # noqa: E402

BLOCK = 6        # sensors per neighbourhood
K = 4            # neighbourhoods = clients


def fake_network():
    """4 neighbourhoods of 6 sensors. Inside each, a ring plus chords with short
    roads (200-800 m); neighbouring blocks joined by one long road (3 km).
    Sensor ids are shuffled so the blocks aren't contiguous index ranges.
    Returns (n, i, j, d, block_of_sensor)."""
    rng = np.random.default_rng(1)
    perm = rng.permutation(K * BLOCK)
    block = np.empty(K * BLOCK, dtype=int)
    edges = []
    for b in range(K):
        ids = perm[b * BLOCK:(b + 1) * BLOCK]
        block[ids] = b
        for a in range(BLOCK):
            edges.append((ids[a], ids[(a + 1) % BLOCK], rng.uniform(200, 800)))
            edges.append((ids[a], ids[(a + 2) % BLOCK], rng.uniform(200, 800)))
    for b in range(K - 1):
        edges.append((perm[b * BLOCK], perm[(b + 1) * BLOCK], 3000.0))
    i, j, d = (np.array(x) for x in zip(*edges))
    return K * BLOCK, i, j, d, block


def fake_flow(n, days=4, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(days * pp.STEPS_PER_DAY)
    base = 200 + 100 * np.sin(2 * np.pi * t / pp.STEPS_PER_DAY)[:, None]
    return np.clip(base + rng.normal(0, 20, (len(t), n)) + rng.uniform(0, 80, n), 0, None)


class TestGraph(unittest.TestCase):

    def test_distance_csv_and_gaussian_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "distance.csv"
            path.write_text("from,to,cost\n0,1,100.0\n1,2,300.0\n2,1,250.0\n3,3,10\n")
            i, j, d = pp.read_distance_csv(path)
        self.assertEqual(i.tolist(), [0, 1, 2, 3])
        self.assertEqual(j.tolist(), [1, 2, 1, 3])
        A = pp.gaussian_adjacency(4, i, j, d)
        sigma = np.std([100.0, 300.0, 250.0, 10.0])
        w = lambda x: np.exp(-x ** 2 / (2 * sigma ** 2))  # noqa: E731
        np.testing.assert_allclose(A, A.T)
        self.assertTrue((np.diag(A) == 0).all())                 # no self loops
        self.assertAlmostEqual(A[0, 1], w(100.0), places=6)
        self.assertAlmostEqual(A[1, 2], w(250.0), places=6)      # duplicate pair: larger weight
        self.assertEqual(int((A > 0).sum()), 4)                  # only listed edges
        with self.assertRaises(ValueError):
            pp.gaussian_adjacency(2, i, j, d)                    # index out of range

    def test_far_edges_stay_in_graph(self):
        A = pp.gaussian_adjacency(3, np.array([0, 1]), np.array([1, 2]), np.array([1.0, 1e6]))
        self.assertGreater(A[1, 2], 0)

    def test_spectral_clients_recover_neighbourhoods(self):
        n, i, j, d, block = fake_network()
        A = pp.gaussian_adjacency(n, i, j, d)
        for seed in (0, 1, 2):
            labels = pp.spatial_clients(A, K, seed=seed)
            self.assertEqual(np.bincount(labels, minlength=K).tolist(), [BLOCK] * K)
            for b in range(K):                                    # one client per block
                self.assertEqual(len(set(labels[block == b])), 1)
            self.assertEqual(labels[0], 0)                        # client 0 holds sensor 0
            firsts = [np.flatnonzero(labels == c)[0] for c in range(K)]
            self.assertEqual(firsts, sorted(firsts))
        np.testing.assert_array_equal(pp.spatial_clients(A, K, seed=3),
                                      pp.spatial_clients(A, K, seed=3))

    def test_disconnected_network(self):
        # blocks with no road between them at all, unit weights (so no sensor
        # is all but cut off from its block by a near-zero kernel weight)
        n, i, j, d, block = fake_network()
        inner = block[i] == block[j]
        A = (pp.gaussian_adjacency(n, i[inner], j[inner], d[inner]) > 0).astype(np.float32)
        for seed in (0, 1, 2):
            labels = pp.spatial_clients(A, K, seed=seed)
            self.assertEqual(sorted(np.bincount(labels).tolist()), [BLOCK] * K)
            for b in range(K):
                self.assertEqual(len(set(labels[block == b])), 1)

    def test_kmeans_basic(self):
        X = np.array([[0, 0], [0, 0.1], [5, 5], [5, 5.1]], dtype=float)
        lab = pp.kmeans(X, 2, seed=0)
        self.assertEqual(lab[0], lab[1])
        self.assertEqual(lab[2], lab[3])
        self.assertNotEqual(lab[0], lab[2])
        with self.assertRaises(ValueError):
            pp.kmeans(X, 5)

    def test_isolated_sensor_gets_self_loop(self):
        A = np.zeros((3, 3), dtype=np.float32)
        A[0, 1] = A[1, 0] = 0.5
        A[1, 2] = A[2, 1] = 0.7
        sub, lonely = pp.client_adjacency(A, np.array([0, 2]))   # the 0-2 pair has no edge
        self.assertEqual(lonely, 2)
        np.testing.assert_array_equal(sub, np.eye(2, dtype=np.float32))
        # the GCN normalisation is unchanged by the loop: weight 1 either way
        np.testing.assert_allclose(normalise_adjacency(sub), normalise_adjacency(np.zeros((2, 2))))
        sub, lonely = pp.client_adjacency(A, np.array([0, 1]))
        self.assertEqual(lonely, 0)
        self.assertEqual(sub[0, 0], 0)


class TestTensor(unittest.TestCase):

    def test_time_features(self):
        T = 3 * pp.STEPS_PER_DAY
        f = pp.time_features(T, "2018-01-30")          # Tuesday; Feb 1 is day 2
        self.assertEqual(f.shape, (T, 5))
        self.assertAlmostEqual(f[0, 0], 0.0)
        self.assertAlmostEqual(f[0, 1], 1.0)
        self.assertAlmostEqual(f[1, 0], np.sin(2 * np.pi / 288), places=6)
        self.assertAlmostEqual(f[0, 2], np.sin(2 * np.pi * 1 / 7), places=6)     # Tuesday = 1
        self.assertAlmostEqual(f[288, 2], np.sin(2 * np.pi * 2 / 7), places=6)
        self.assertAlmostEqual(f[0, 4], 1 / 12, places=6)
        self.assertAlmostEqual(f[2 * 288, 4], 2 / 12, places=6)
        # same encodings as the LargeST tensors: 2017-01-01 (Sunday) at step 0
        g = pp.time_features(2, "2017-01-01")
        np.testing.assert_allclose(g[0], [0.0, 1.0, -0.7818313, 0.62349004, 0.08333334], atol=1e-6)

    def test_flow_scaled_on_train_span(self):
        flow = fake_flow(5)
        tensor, mean, std = pp.client_tensor(flow, pp.time_features(len(flow), "2018-01-01"))
        tr, _, _ = chronological_split(len(flow))
        self.assertEqual(tensor.shape, (len(flow), 5, 6))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertAlmostEqual(mean, flow[tr].mean())
        self.assertAlmostEqual(float(tensor[tr, :, 0].mean()), 0.0, places=4)
        self.assertAlmostEqual(float(tensor[tr, :, 0].std()), 1.0, places=4)
        np.testing.assert_allclose(tensor[..., 0] * std + mean, flow, rtol=1e-5, atol=1e-3)


class TestEndToEnd(unittest.TestCase):

    def test_written_clients_load_in_runner_format(self):
        n, i, j, d, block = fake_network()
        A = pp.gaussian_adjacency(n, i, j, d)
        flow = fake_flow(n)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "data_fake"
            (out / "client_7").mkdir(parents=True)               # stale folder from an older run
            with contextlib.redirect_stdout(io.StringIO()):
                labels = pp.write_clients(flow, A, out, "fake", "2018-01-01", k=K, seed=0)
            dirs = find_district_dirs(str(out))
            self.assertEqual([Path(x).name for x in dirs], [f"client_{c}" for c in range(K)])

            seen = []
            for c, dd in enumerate(dirs):
                ids = np.load(Path(dd) / "metadata.npz")["sensor_id"]
                np.testing.assert_array_equal(ids, np.flatnonzero(labels == c))
                seen += ids.tolist()
                tensor, adj, scaler = load_district(dd)
                self.assertEqual(tensor.shape, (len(flow), len(ids), 6))
                np.testing.assert_allclose(adj, A[np.ix_(ids, ids)])
                info = json.loads((Path(dd) / "info.json").read_text())
                self.assertEqual(info["flow_temporal_features"], pp.FEATURE_NAMES)
                self.assertEqual(scaler.mean, info["flow_normalization"]["mean"])
                np.testing.assert_allclose(scaler.inverse_transform(tensor[..., 0]),
                                           flow[:, ids], rtol=1e-5, atol=1e-3)
            self.assertEqual(sorted(seen), list(range(n)))        # a partition of the sensors

            clients = prepare_all_districts(dirs, lazy=True)
            self.assertEqual([c["n_nodes"] for c in clients], [BLOCK] * K)
            self.assertTrue(all(c["n_features"] == 6 for c in clients))
            X, Y = clients[0]["train"].get(0)
            self.assertEqual(X.shape, (12, BLOCK, 6))
            self.assertEqual(Y.shape, (BLOCK, 5))

    def test_failed_download_prints_urls(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(pp.urllib.request, "urlopen", side_effect=OSError("offline")):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertIsNone(pp.load_raw("pems08", tmp))
            text = buf.getvalue()
            self.assertIn(pp.DATASETS["pems08"]["npz_urls"][0], text)
            self.assertIn(pp.DATASETS["pems08"]["csv_urls"][0], text)
            self.assertEqual(list(Path(tmp).iterdir()), [])        # no partial files left


if __name__ == "__main__":
    unittest.main()
