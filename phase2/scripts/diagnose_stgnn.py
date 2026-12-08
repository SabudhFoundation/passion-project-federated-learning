"""Central (non-federated) diagnostic for the STGNN backbone on one district.

Trains each variant from the same seed on one district for a few capped epochs on
CPU and prints, per epoch, train and val MAE in vehicles, then a table with:
  val MAE / R2       overall, inverse-scaled
  MAE 15 / 75 min    first and last forecast step (a model that ignores the
                     sensor's recent values has a flat MAE across steps)
  corr own           mean over sensors of corr(prediction_i, target_i), 15-min step
  corr nbr           mean over sensors of corr(prediction_i, mean of the
                     neighbours' targets); corr nbr > corr own means the
                     prediction tracks the neighbourhood, not the sensor
  level err          mean over sensors of |mean_t pred_i - mean_t target_i|

Variants:
  gru              GRU-only baseline (--model gru)
  stgnn_v8         the STGNN as it was up to v8: GAT without self-loops -> GCN -> GRU
  v8_no_gat        v8 with the GAT replaced by a linear layer (GCN -> GRU)
  v8_no_gcn        v8 without the GCN (GAT -> GRU)
  v8_own_gru_skip  v8 plus a second GRU over the sensor's own inputs, added to z
  v8_gat_selfloop  v8 with self-loops in the GAT mask, nothing else changed
  stgnn_fixed      the current STGNN (GAT with self-loops + input skip)

Run from phase2/:
    python scripts/diagnose_stgnn.py --data data_real/district_5 --epochs 5 --max-batches 100
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.district_data import load_district, normalise_adjacency  # noqa: E402
from src.data.windowing import prepare_district_lazy  # noqa: E402
from src.models.stgnn import STGNN, GRUBaseline  # noqa: E402


class Ablation(STGNN):
    """The v8 STGNN forward with switches, built on the current STGNN's layers."""

    def __init__(self, *a, use_gat=True, use_gcn=True, own_gru_skip=False,
                 gat_self_loops=False, input_skip=False, **kw):
        super().__init__(*a, gat_self_loops=gat_self_loops, input_skip=input_skip, **kw)
        self.use_gat, self.use_gcn = use_gat, use_gcn
        fin, c = self.gat.lin.in_features, self.gat.lin.out_features
        if not use_gat:
            self.lin_in = nn.Linear(fin, c)
        if own_gru_skip:
            self.own_gru = nn.GRU(fin, self.gru.hidden_size, num_layers=2, batch_first=True,
                                  dropout=0.2)
            self.own_norm = nn.LayerNorm(self.gru.hidden_size)
        else:
            self.own_gru = None

    def forward(self, x, adj_mask, adj_norm):
        B, T, N, Fin = x.shape
        xs = x.reshape(B * T, N, Fin)
        hs = F.elu(self.gat(xs, adj_mask)) if self.use_gat else F.elu(self.lin_in(xs))
        if self.use_gcn:
            hs = F.elu(self.gcn(hs, adj_norm))
        if self.skip is not None:
            hs = hs + self.skip(xs)
        C = hs.shape[-1]
        hs = hs.reshape(B, T, N, C).permute(0, 2, 1, 3).reshape(B * N, T, C)
        out, _ = self.gru(hs)
        z = self.norm(out[:, -1, :])
        if self.own_gru is not None:
            own, _ = self.own_gru(x.permute(0, 2, 1, 3).reshape(B * N, T, Fin))
            z = z + self.own_norm(own[:, -1, :])
        return self.head(z).reshape(B, N, self.horizon)


VARIANTS = {
    "gru": lambda kw: GRUBaseline(**kw),
    "stgnn_v8": lambda kw: Ablation(**kw),
    "v8_no_gat": lambda kw: Ablation(use_gat=False, **kw),
    "v8_no_gcn": lambda kw: Ablation(use_gcn=False, **kw),
    "v8_own_gru_skip": lambda kw: Ablation(own_gru_skip=True, **kw),
    "v8_gat_selfloop": lambda kw: Ablation(gat_self_loops=True, **kw),
    "stgnn_fixed": lambda kw: STGNN(**kw),
}


def batches(lw, idx, bs):
    for s in range(0, len(idx), bs):
        xs, ys = zip(*(lw.get(int(i)) for i in idx[s:s + bs]))
        yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def predict(model, lw, idx, mask, norm, bs):
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for xb, yb in batches(lw, idx, bs):
            P.append(model(xb, mask, norm).numpy())
            Y.append(yb.numpy())
    return np.concatenate(P), np.concatenate(Y)


def corr_rows(a, b):
    """Per-column Pearson correlation of (T, N) arrays; NaN for constant columns."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(0) / den


def report(p, y, adj):
    err = p - y
    mae = float(np.abs(err).mean())
    r2 = 1 - float((err ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
    step = np.abs(err).mean(axis=(0, 1))
    p0, y0 = p[..., 0], y[..., 0]                        # (windows, N), 15-min step
    own = np.nanmean(corr_rows(p0, y0))
    a = (adj > 0).astype(np.float64)
    np.fill_diagonal(a, 0)
    deg = a.sum(1)
    nbr_y = (y0 @ a.T) / np.maximum(deg, 1)              # mean of the neighbours' targets
    nbr = np.nanmean(corr_rows(p0, nbr_y)[deg > 0])
    level = float(np.abs(p0.mean(0) - y0.mean(0)).mean())
    return {"mae": mae, "r2": r2, "mae15": float(step[0]), "mae75": float(step[-1]),
            "own": float(own), "nbr": float(nbr), "level": level}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_real/district_5")
    ap.add_argument("--resample", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-batches", type=int, default=100)
    ap.add_argument("--val-windows", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--head", default="fc")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tensor, adj, scaler = load_district(args.data, resample=args.resample)
    prep = prepare_district_lazy(tensor, scaler=scaler)
    train, val = prep["train"], prep["val"]
    scaler = prep["scaler"]
    mask = torch.from_numpy((adj > 0).astype(np.float32))
    norm = torch.from_numpy(normalise_adjacency(adj).astype(np.float32))
    N = tensor.shape[1]
    print(f"{args.data}: N={N}, train windows {len(train)}, val windows {len(val)}, "
          f"self-loops in adjacency: {int((np.diag(adj) > 0).sum())}/{N}, "
          f"mean degree {float((adj > 0).sum(1).mean()):.1f}")
    val_idx = np.linspace(0, len(val) - 1, min(args.val_windows, len(val))).astype(int)
    inv = scaler.inverse_transform

    rows = {}
    for name in args.variants.split(","):
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        kw = dict(n_nodes=N, in_features=tensor.shape[2], head=args.head, horizon=5,
                  kan_hidden=(64,), taylor_order=1)
        model = VARIANTS[name](kw)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        crit = nn.HuberLoss()
        t0 = time.time()
        print(f"\n{name} ({sum(p.numel() for p in model.parameters()):,} params)")
        for ep in range(1, args.epochs + 1):
            model.train()
            idx = rng.permutation(len(train))[: args.max_batches * args.batch_size]
            tr_abs, n = 0.0, 0
            for xb, yb in batches(train, idx, args.batch_size):
                opt.zero_grad()
                out = model(xb, mask, norm)
                loss = crit(out, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tr_abs += float((out.detach() - yb).abs().sum()) * scaler.std
                n += yb.numel()
            p, y = predict(model, val, val_idx, mask, norm, args.batch_size)
            r = report(inv(p), inv(y), adj)
            print(f"  epoch {ep} | train MAE {tr_abs / n:7.2f} | val MAE {r['mae']:7.2f} | "
                  f"R2 {r['r2']:+.3f} | corr own {r['own']:.3f} nbr {r['nbr']:.3f} | "
                  f"{time.time() - t0:.0f} s", flush=True)
        rows[name] = r

    print(f"\nval split, {args.data}, {args.epochs} epochs x {args.max_batches} batches, "
          f"head {args.head}, seed {args.seed}")
    print(f"{'variant':18} {'val MAE':>8} {'R2':>6} {'MAE 15m':>8} {'MAE 75m':>8} "
          f"{'corr own':>9} {'corr nbr':>9} {'level err':>10}")
    for name, r in rows.items():
        print(f"{name:18} {r['mae']:8.2f} {r['r2']:6.3f} {r['mae15']:8.2f} {r['mae75']:8.2f} "
              f"{r['own']:9.3f} {r['nbr']:9.3f} {r['level']:10.2f}")


if __name__ == "__main__":
    main()
