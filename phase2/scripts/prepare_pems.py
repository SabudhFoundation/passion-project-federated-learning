"""Download PEMS04 and PEMS08 and split each into federated clients in our format.

PEMS04 and PEMS08 are the standard ASTGCN / STSGCN benchmark versions:

  PEMS04  307 sensors, 16992 steps (2018-01-01 .. 2018-02-28), 5-min
  PEMS08  170 sensors, 17856 steps (2016-07-01 .. 2016-08-31), 5-min

Each comes as <name>.npz with data (T, N, 3) = flow, occupancy, speed (only
flow is used) and a distance CSV (from, to, cost) listing road-network edges
with their length.

Each network is split into --clients clients by spatial clustering of its graph:
k-means on the spectral embedding of the adjacency (seeded). Every client is
written in the district format the runner reads, so run_federated_local.py
loads it unchanged:

  <out>/data_pems04/client_0 .. client_3/
      flow_temporal.npz  data (T, n, 6): flow (z-scored), tod_sin, tod_cos,
                         dow_sin, dow_cos, month, the same channels and
                         encodings as the LargeST districts
      adjacency.npz      adj (n, n), Gaussian kernel of the road distances
      metadata.npz       sensor_id (index in the full network), client label
      info.json          flow_normalization mean/std and how the client was made

The flow is z-scored per client with the mean/std of its training span (the
first 70% of steps, the same chronological split the runner uses), so no
validation or test data leaks into the scaling.

Usage, from phase2/:
    python scripts/prepare_pems.py                    # writes ./data_pems04, ./data_pems08
    python scripts/prepare_pems.py --out $SCRATCH/fedkan
    python scripts/prepare_pems.py --datasets pems08 --clients 4 --seed 0

Raw files are downloaded into <out>/pems_raw/ (skipped if already there). If no
download works, the script prints the exact URLs; download them by hand into
that folder and run it again.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.windowing import chronological_split  # noqa: E402

STEPS_PER_DAY = 288           # 5-min data
FEATURE_NAMES = ["flow", "tod_sin", "tod_cos", "dow_sin", "dow_cos", "month"]

# Public copies of the ASTGCN data (the PEMS04 / PEMS08 files shipped with the
# ASTGCN code, as used by ASTGCN and STSGCN). Tried in order.
ASTGCN_RAW = "https://raw.githubusercontent.com/Davidham3/ASTGCN/master/data"
DATASETS = {
    "pems04": {
        "n_nodes": 307, "n_steps": 16992, "start": "2018-01-01",
        "npz_urls": [f"{ASTGCN_RAW}/PEMS04/pems04.npz"],
        "csv_urls": [f"{ASTGCN_RAW}/PEMS04/distance.csv"],
    },
    "pems08": {
        "n_nodes": 170, "n_steps": 17856, "start": "2016-07-01",
        "npz_urls": [f"{ASTGCN_RAW}/PEMS08/pems08.npz"],
        "csv_urls": [f"{ASTGCN_RAW}/PEMS08/distance.csv"],
    },
}


# ---------------------------------------------------------------------------
# graph
# ---------------------------------------------------------------------------

def read_distance_csv(path):
    """(from, to, cost) rows -> int arrays i, j and float array d. Header optional."""
    rows = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            try:
                rows.append((int(float(row[0])), int(float(row[1])), float(row[2])))
            except ValueError:
                continue                     # header line
    if not rows:
        raise ValueError(f"no edges in {path}")
    e = np.array(rows, dtype=np.float64)
    return e[:, 0].astype(int), e[:, 1].astype(int), e[:, 2]


def gaussian_adjacency(n, i, j, d):
    """Weighted symmetric adjacency from road distances, Gaussian kernel.

    Same kernel as build_adjacency_from_coords in src/data/district_data.py:
    w = exp(-d^2 / (2 sigma^2)), sigma = std of the distances, symmetrised with
    the larger weight. Only the edges in the CSV are connected; no self loops.
    Weights are kept strictly positive so every listed edge stays in the graph
    (the loader's attention mask is adj > 0).
    """
    i, j, d = np.asarray(i), np.asarray(j), np.asarray(d, dtype=np.float64)
    if i.size and (min(i.min(), j.min()) < 0 or max(i.max(), j.max()) >= n):
        raise ValueError(f"edge index out of range for n={n}")
    sigma = float(d.std()) or 1.0
    w = np.exp(-(d ** 2) / (2 * sigma ** 2))
    w = np.maximum(w, np.finfo(np.float32).tiny)
    A = np.zeros((n, n), dtype=np.float64)
    keep = i != j
    for a, b, v in zip(i[keep], j[keep], w[keep]):
        A[a, b] = A[b, a] = max(A[a, b], v)
    return A.astype(np.float32)


def spectral_embedding(A, k):
    """(n, k - 1) spectral embedding of the normalised (regularised) adjacency.

    Eigenvectors 2..k of D^-1/2 A D^-1/2 by decreasing eigenvalue (the
    normalised Laplacian's k - 1 smallest nontrivial ones), rows scaled to unit
    length as in Ng-Jordan-Weiss. The leading eigenvector is dropped, as in
    Laplacian eigenmaps: it is proportional to sqrt(degree) and says nothing
    about where a sensor is, and k - 1 directions are enough to separate k
    clusters. A is regularised as in Amini et al. / Qin and Rohe (tau/n added to
    every entry, tau = mean degree) so the disconnected pieces of the road graph
    (PEMS04 has 12) don't each take an eigenvector and come out as tiny
    clusters. On these sparse, tree-like road graphs the clusters are still
    uneven; prepare_pems prints the sizes.
    """
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    if not 2 <= k < n:
        raise ValueError(f"need 2 <= k < n sensors, got k={k}, n={n}")
    deg = A.sum(1)
    tau = float(deg.mean()) or 1.0
    A_reg = A + tau / n
    dinv = 1.0 / np.sqrt(deg + tau)
    M = dinv[:, None] * A_reg * dinv[None, :]
    _, vecs = np.linalg.eigh(M)              # ascending eigenvalues
    U = vecs[:, -k:-1]
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    return U / np.where(norms > 0, norms, 1.0)


def kmeans(X, k, seed=0, n_init=20, max_iter=300):
    """Plain k-means with k-means++ starts, best of n_init by inertia. Seeded."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"k={k} must be between 1 and the number of points ({n})")
    rng = np.random.default_rng(seed)
    best, best_inertia = None, np.inf
    for _ in range(n_init):
        C = X[[rng.integers(n)]]
        for _ in range(1, k):                # k-means++
            d2 = ((X[:, None] - C[None]) ** 2).sum(-1).min(1)
            p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
            C = np.vstack([C, X[rng.choice(n, p=p)]])
        labels = None
        for _ in range(max_iter):
            d2 = ((X[:, None] - C[None]) ** 2).sum(-1)
            new = d2.argmin(1)
            for c in range(k):               # refill an empty cluster with the worst-fit point
                if not (new == c).any():
                    far = d2[np.arange(n), new].argmax()
                    new[far] = c
                    d2[far] = 0
            if labels is not None and (new == labels).all():
                break
            labels = new
            C = np.stack([X[labels == c].mean(0) for c in range(k)])
        inertia = float(((X - C[labels]) ** 2).sum())
        if inertia < best_inertia - 1e-12:
            best, best_inertia = labels.copy(), inertia
    return best


def spatial_clients(A, k, seed=0):
    """Client label (0..k-1) per sensor: k-means on the spectral embedding of A.

    Labels are renumbered so client 0 holds the lowest sensor index, client 1 the
    lowest index among the rest, and so on, so the result does not depend on the
    arbitrary k-means label order.
    """
    if k == 1:
        return np.zeros(len(A), dtype=int)
    raw = kmeans(spectral_embedding(A, k), k, seed=seed)
    order = sorted(range(k), key=lambda c: int(np.flatnonzero(raw == c)[0]))
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return remap[raw]


def client_adjacency(A, nodes):
    """Sub-graph of A on `nodes` (edges to other clients are dropped).

    A sensor left with no edge gets a self loop of weight 1. Without one, its
    row of the attention mask is empty and the GAT softmax gives NaN; with it,
    the GAT attends to the sensor itself, and the GCN normalisation
    D^-1/2 (A + I) D^-1/2 gives it the same weight 1 as without the loop.
    """
    sub = A[np.ix_(nodes, nodes)].astype(np.float32).copy()
    lonely = sub.sum(1) == 0
    sub[lonely, lonely] = 1.0
    return sub, int(lonely.sum())


# ---------------------------------------------------------------------------
# tensor
# ---------------------------------------------------------------------------

def time_features(n_steps, start, steps_per_day=STEPS_PER_DAY):
    """(T, 5): tod_sin, tod_cos, dow_sin, dow_cos, month, as in the LargeST tensors
    (time of day over one day, weekday Monday=0 over 7, calendar month / 12)."""
    t = np.arange(n_steps)
    tod = 2 * np.pi * (t % steps_per_day) / steps_per_day
    day0 = dt.date.fromisoformat(start)
    days = [day0 + dt.timedelta(days=int(x)) for x in range(n_steps // steps_per_day + 1)]
    dow = np.array([d.weekday() for d in days])[t // steps_per_day]
    month = np.array([d.month for d in days])[t // steps_per_day]
    return np.stack([np.sin(tod), np.cos(tod),
                     np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
                     month / 12.0], axis=1).astype(np.float32)


def client_tensor(flow, tfeat):
    """flow (T, n) raw, tfeat (T, 5) -> (T, n, 6) float32 with flow z-scored by
    the training span, plus (mean, std)."""
    T, n = flow.shape
    tr, _, _ = chronological_split(T)
    mean = float(flow[tr].mean())
    std = float(flow[tr].std()) or 1.0
    out = np.empty((T, n, 6), dtype=np.float32)
    out[..., 0] = (flow - mean) / std
    out[..., 1:] = tfeat[:, None, :]
    return out, mean, std


def write_clients(flow, A, out_dir, name, start, k=4, seed=0, source=""):
    """Split one network into k spatial clients and write them under out_dir.

    flow (T, N) raw flow, A (N, N) adjacency. Returns the client label per sensor.
    """
    out_dir = Path(out_dir)
    T, N = flow.shape
    labels = spatial_clients(A, k, seed=seed)
    tfeat = time_features(T, start)
    if out_dir.exists():
        for old in out_dir.glob("client_*"):  # a rerun with fewer clients leaves no stale ones
            shutil.rmtree(old)
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in range(k):
        nodes = np.flatnonzero(labels == c)
        sub, lonely = client_adjacency(A, nodes)
        tensor, mean, std = client_tensor(flow[:, nodes], tfeat)
        cd = out_dir / f"client_{c}"
        cd.mkdir()
        np.savez_compressed(cd / "flow_temporal.npz", data=tensor,
                            feature_names=np.array(FEATURE_NAMES))
        np.savez_compressed(cd / "adjacency.npz", adj=sub)
        np.savez_compressed(cd / "metadata.npz", sensor_id=nodes.astype(np.int64),
                            client=np.full(len(nodes), c, dtype=np.int64))
        info = {
            "dataset": name,
            "client": c,
            "n_clients": k,
            "split": "k-means on the spectral embedding of the adjacency",
            "split_seed": seed,
            "source": source,
            "start_date": start,
            "raw_time_interval_minutes": 5,
            "flow_temporal_file": "flow_temporal.npz",
            "flow_temporal_shape": list(tensor.shape),
            "flow_temporal_features": FEATURE_NAMES,
            "flow_normalization": {
                "applied": True,
                "method": "client standardization, training span (first 70% of steps)",
                "formula": "(flow - mean) / std",
                "mean": mean,
                "std": std,
                "inverse_formula": "flow = normalized_flow * std + mean",
            },
            "adjacency": "Gaussian kernel exp(-d^2 / (2 sigma^2)) of the road distances, "
                         "sigma = std over the network's edges; edges to other clients dropped",
            "edges": int((sub[~np.eye(len(nodes), dtype=bool)] > 0).sum() // 2),
            "self_loops_for_isolated_sensors": lonely,
            "sensor_ids": "metadata.npz sensor_id (index in the full network)",
        }
        (cd / "info.json").write_text(json.dumps(info, indent=2))
        print(f"  {cd}: {len(nodes)} sensors, {info['edges']} edges"
              f"{f', {lonely} isolated (self loop)' if lonely else ''}, "
              f"flow mean {mean:.1f} std {std:.1f}")
    return labels


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------

def download(urls, dest):
    """First URL that works -> dest. Returns the URL used, or None."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return "existing file"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        tmp = dest.with_name(dest.name + ".part")
        try:
            print(f"  downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            tmp.replace(dest)
            return url
        except Exception as e:                # try the next mirror
            print(f"    failed: {e}")
            tmp.unlink(missing_ok=True)
    return None


def load_raw(name, raw_dir):
    spec = DATASETS[name]
    npz_path = Path(raw_dir) / f"{name}.npz"
    csv_path = Path(raw_dir) / f"{name}_distance.csv"
    got_npz = download(spec["npz_urls"], npz_path)
    got_csv = download(spec["csv_urls"], csv_path)
    if got_npz is None or got_csv is None:
        print(f"\ncould not download {name}. Download these by hand and save them as:")
        if got_npz is None:
            print(f"  {spec['npz_urls'][0]}\n    -> {npz_path.resolve()}")
        if got_csv is None:
            print(f"  {spec['csv_urls'][0]}\n    -> {csv_path.resolve()}")
        print("then run this script again.")
        return None

    data = np.load(npz_path)["data"]
    if data.shape[:2] != (spec["n_steps"], spec["n_nodes"]):
        raise ValueError(f"{npz_path}: shape {data.shape}, expected "
                         f"({spec['n_steps']}, {spec['n_nodes']}, 3)")
    flow = data[..., 0].astype(np.float64)
    if not np.isfinite(flow).all():
        raise ValueError(f"{npz_path}: flow has NaN or inf")
    i, j, d = read_distance_csv(csv_path)
    A = gaussian_adjacency(spec["n_nodes"], i, j, d)
    src = spec["npz_urls"][0].rsplit("/", 1)[0] if got_npz != "existing file" else str(npz_path)
    return flow, A, len(i), src


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=sorted(DATASETS))
    p.add_argument("--out", default=".", help="writes <out>/data_pems04 etc. (default: .)")
    p.add_argument("--raw-dir", default="", help="raw downloads (default: <out>/pems_raw)")
    p.add_argument("--clients", type=int, default=4)
    p.add_argument("--seed", type=int, default=0, help="k-means seed")
    args = p.parse_args()

    out = Path(args.out)
    raw_dir = Path(args.raw_dir) if args.raw_dir else out / "pems_raw"
    missing = []
    for name in args.datasets:
        print(f"{name}:")
        raw = load_raw(name, raw_dir)
        if raw is None:
            missing.append(name)
            continue
        flow, A, n_edges, src = raw
        print(f"  flow {flow.shape}, {n_edges} distance rows, "
              f"{int((A > 0).sum() // 2)} undirected edges")
        labels = write_clients(flow, A, out / f"data_{name}", name, DATASETS[name]["start"],
                               k=args.clients, seed=args.seed, source=src)
        print(f"  client sizes: {np.bincount(labels, minlength=args.clients).tolist()}")
    if missing:
        raise SystemExit(f"not prepared: {', '.join(missing)} (see the URLs above)")


if __name__ == "__main__":
    main()
