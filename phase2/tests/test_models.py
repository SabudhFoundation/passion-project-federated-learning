"""Unit tests for the GRU-only baseline (src/models/stgnn.py: GRUBaseline, --model gru).

Run from phase2/:  python -m unittest discover -s tests -v
Needs torch; skipped without it.
"""

import importlib.util
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

PHASE2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE2))

try:
    import torch
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

B, T, N, F_IN, H = 3, 12, 7, 6, 5


def ring_adjacency(n):
    a = torch.zeros(n, n)
    for i in range(n):
        a[i, (i + 1) % n] = a[(i + 1) % n, i] = 1.0
    return a


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class TestGRUBaseline(unittest.TestCase):

    def setUp(self):
        from src.models.stgnn import MODELS, normalise_adjacency
        self.MODELS = MODELS
        torch.manual_seed(0)
        self.x = torch.randn(B, T, N, F_IN)
        self.mask = ring_adjacency(N)
        self.norm = normalise_adjacency(self.mask)

    def make(self, model, head="fc"):
        torch.manual_seed(0)
        m = self.MODELS[model](n_nodes=N, in_features=F_IN, head=head, taylor_order=1,
                               horizon=H, kan_hidden=(16,))
        return m.eval()

    def test_output_shape_for_every_head(self):
        for head in ("fc", "taylor", "bspline"):
            y = self.make("gru", head)(self.x, self.mask, self.norm)
            self.assertEqual(tuple(y.shape), (B, N, H), head)
            self.assertTrue(torch.isfinite(y).all(), head)

    def test_has_no_graph_layers(self):
        m = self.make("gru")
        self.assertFalse(hasattr(m, "gat") or hasattr(m, "gcn"))
        self.assertFalse(any(k.startswith(("gat.", "gcn.")) for k in m.state_dict()))
        self.assertEqual(m.gru.input_size, F_IN)
        self.assertLess(m.n_params(), self.make("stgnn").n_params())

    def test_same_head_as_stgnn(self):
        for head in ("fc", "taylor", "bspline"):
            self.assertEqual(self.make("gru", head).head_params(),
                             self.make("stgnn", head).head_params(), head)

    def test_adjacency_is_ignored(self):
        m = self.make("gru")
        y = m(self.x, self.mask, self.norm)
        full = torch.ones(N, N)
        torch.testing.assert_close(y, m(self.x, full, full))
        torch.testing.assert_close(y, m(self.x))

    def test_sensors_are_independent(self):
        # changing sensor 0's history changes only sensor 0's forecast; the STGNN
        # passes it on to the neighbours (sensors 1 and N-1 on the ring)
        x2 = self.x.clone()
        x2[:, :, 0, :] += 3.0
        for model, leaks in (("gru", False), ("stgnn", True)):
            m = self.make(model)
            d = (m(x2, self.mask, self.norm) - m(self.x, self.mask, self.norm)).abs()
            self.assertGreater(d[:, 0].max().item(), 1e-4, model)
            self.assertEqual(d[:, 1:].max().item() > 1e-6, leaks, model)

    def test_one_training_step(self):
        m = self.make("gru").train()
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        y = torch.randn(B, N, H)
        loss0 = None
        for _ in range(20):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(m(self.x, self.mask, self.norm), y)
            loss.backward()
            opt.step()
            loss0 = loss0 if loss0 is not None else loss.item()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
        self.assertLess(loss.item(), loss0)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class TestRunnerWithGRU(unittest.TestCase):

    def test_runner_end_to_end(self):
        """run_federated_local.py --model gru on 2 tiny synthetic districts, 1 round."""
        spec = importlib.util.spec_from_file_location(
            "make_synth", PHASE2 / "scripts" / "make_synthetic_districts.py")
        synth = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(synth)
        with tempfile.TemporaryDirectory() as tmp:
            synth.OUT = Path(tmp) / "data"
            synth.N_DISTRICTS = 2
            synth.DAYS = 8
            with redirect_stdout(io.StringIO()):
                synth.main()
            out = Path(tmp) / "gru.json"
            proc = subprocess.run(
                [sys.executable, "run_federated_local.py", "--model", "gru", "--head", "fc",
                 "--data", str(synth.OUT), "--rounds", "1", "--max-train-batches", "2",
                 "--max-val-batches", "2", "--eval-split", "test", "--device", "cpu",
                 "--agg", "traffic", "--agg-signed", "--agg-coef=-0.5,1,0.2,0,-1,0.3",
                 "--out", str(out)],
                cwd=PHASE2, capture_output=True, text=True, timeout=600)
            self.assertEqual(proc.returncode, 0, proc.stdout[-2000:] + proc.stderr[-2000:])
            r = json.loads(out.read_text())
        self.assertEqual(r["args"]["model"], "gru")
        self.assertEqual(len(r["clients"]), 2)
        self.assertEqual(len(r["rounds"]), 1)
        for split in ("fp32", "int8_head"):
            self.assertTrue(math.isfinite(r["final"][split]["mae"]), split)
        self.assertAlmostEqual(sum(r["rounds"][0]["agg_weights"]), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
