"""Load per-district NPZ files and build per-client datasets and adjacency.

Reads the LargeST preprocessing output directly:
  flow_temporal.npz  the (timesteps, sensors, 6) tensor (flow + time encodings)
  metadata.npz       static sensor features including lat/lng
  info.json          flow normalization mean/std (flow is already z-scored)

The preprocessing does not output an adjacency matrix, so the graph is built here
from sensor coordinates: sensors that are close on the map are connected. Falls
back to reading an adjacency file if one is present.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from .windowing import (
    HORIZON,
    LOOKBACK,
    Scaler,
    prepare_district,
    prepare_district_lazy,
)

# File-name candidates (handles both Revanth's output and the synthetic test data).
FLOW_FILES = ("flow_temporal.npz", "flow.npz", "flow_tensor.npz")
META_FILES = ("metadata.npz", "meta.npz")
ADJ_FILES = ("adjacency.npz", "adj.npz")
INFO_FILES = ("info.json",)


def _find(d: Path, names, required=True):
    for n in names:
        if (d / n).exists():
            return d / n
    if required:
        raise FileNotFoundError(f"none of {names} found in {d}")
    return None


def _pick_3d_array(npz):
    """Return the first 3D array in an npz (the flow tensor), auto-detecting the key."""
    for k in npz.files:
        a = npz[k]
        if getattr(a, "ndim", 0) == 3:
            return a.astype(np.float32)
    raise ValueError(f"no 3D array found in npz (keys: {list(npz.files)})")


def _read_latlng(meta_npz):
    """Pull lat/lng from metadata.npz.

    Handles two layouts:
      (a) separate arrays keyed 'lat'/'lng' (or similar), or
      (b) a static-feature matrix (N, F) where the first two columns are
          lat/lng (the LargeST pipeline's metadata 'features' matrix:
          [lat_normalized, lng_normalized, lanes, dir_N, dir_S, dir_E, dir_W]).
    """
    keys = {k.lower(): k for k in meta_npz.files}
    lat_k = next((keys[c] for c in ("lat", "latitude", "y") if c in keys), None)
    lng_k = next((keys[c] for c in ("lng", "lon", "long", "longitude", "x") if c in keys), None)
    if lat_k is not None and lng_k is not None:
        return (meta_npz[lat_k].astype(np.float64).ravel(),
                meta_npz[lng_k].astype(np.float64).ravel())

    # Fallback: a 2D feature matrix, first two columns are lat/lng.
    for k in meta_npz.files:
        a = meta_npz[k]
        if getattr(a, "ndim", 0) == 2 and a.shape[1] >= 2:
            return (a[:, 0].astype(np.float64), a[:, 1].astype(np.float64))
    return None


def build_adjacency_from_coords(lat, lng, k=8):
    """k-nearest-neighbour graph from sensor coordinates, Gaussian-weighted.

    Standard construction for traffic GNNs when no explicit road graph is given:
    connect each sensor to its k closest sensors, weight by distance with a
    Gaussian kernel, and symmetrise.
    """
    n = len(lat)
    coords = np.stack([lat, lng], axis=1)
    # pairwise euclidean distance on (lat, lng)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1))

    sigma = dist[dist > 0].std() or 1.0
    A = np.zeros((n, n), dtype=np.float32)
    k = min(k, n - 1)
    for i in range(n):
        nearest = np.argsort(dist[i])[1 : k + 1]  # skip self
        for j in nearest:
            w = float(np.exp(-(dist[i, j] ** 2) / (2 * sigma ** 2)))
            A[i, j] = A[j, i] = max(A[i, j], w)
    return A


def resample_tensor(tensor: np.ndarray, factor: int) -> np.ndarray:
    """Merge every `factor` steps into one (3 turns 5-min data into 15-min).
    Flow (channel 0) is averaged; time features keep the first step of each block."""
    if factor <= 1:
        return tensor
    T = (tensor.shape[0] // factor) * factor
    blocks = tensor[:T].reshape(T // factor, factor, *tensor.shape[1:])
    out = blocks[:, 0].copy()
    out[..., 0] = blocks[..., 0].mean(axis=1)
    return out


def _stream_npz_3d(path, factor: int, chunk_mb: int = 256):
    """Read the first 3D array of an .npz and resample it, a few rows at a time.

    Gives exactly resample_tensor(_pick_3d_array(np.load(path)), factor), but the
    full-resolution array is never held in memory: rows are decompressed from the
    zip member in chunks of whole resample blocks, resampled, and written into the
    output. Peak memory is the resampled tensor plus one chunk, instead of about
    twice the full-resolution tensor (5.9 GB for district 4 at 5-min, x2 for the
    float32 copy). Returns None if the member can't be streamed (falls back to
    np.load in load_district).
    """
    fmt = np.lib.format
    with zipfile.ZipFile(path) as zf:
        for member in zf.namelist():
            if not member.endswith(".npy"):
                continue
            with zf.open(member) as f:
                version = fmt.read_magic(f)
                if version == (1, 0):
                    shape, fortran, dtype = fmt.read_array_header_1_0(f)
                elif version in ((2, 0), (3, 0)):
                    shape, fortran, dtype = fmt.read_array_header_2_0(f)
                else:
                    return None
                if len(shape) != 3:
                    continue
                if fortran or dtype.hasobject:
                    return None
                T, N, Fe = shape
                factor = max(int(factor), 1)
                T_out = T // factor
                out = np.empty((T_out, N, Fe), dtype=np.float32)
                row_bytes = N * Fe * dtype.itemsize
                blocks_per_chunk = max(1, (chunk_mb << 20) // (row_bytes * factor))
                done = 0
                while done < T_out:
                    nb = min(blocks_per_chunk, T_out - done)
                    nbytes = nb * factor * row_bytes
                    buf = f.read(nbytes)
                    if len(buf) != nbytes:
                        raise ValueError(f"{path}:{member} ended early")
                    chunk = np.frombuffer(buf, dtype=dtype).reshape(nb * factor, N, Fe)
                    chunk = chunk.astype(np.float32, copy=False)
                    out[done:done + nb] = resample_tensor(chunk, factor)
                    done += nb
                return out
    return None


CLIENT_DIR_PATTERNS = ("district_*", "client_*")   # LargeST districts, PEMS spatial clients


def find_district_dirs(data: str):
    """district_* (or client_*, see scripts/prepare_pems.py) folders under one
    folder or several comma-separated ones.

    Sorted by folder name (so a single folder gives the same client order as
    before). The same district name in two folders is an error.
    """
    dirs = []
    for root in [d.strip() for d in str(data).split(",") if d.strip()]:
        found = sorted({p for pat in CLIENT_DIR_PATTERNS for p in Path(root).glob(pat)})
        if not found:
            raise FileNotFoundError(f"no district_* or client_* folders under {root}")
        dirs += [p for p in found if p.is_dir()]
    names = [p.name for p in dirs]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"districts found in more than one --data folder: {dup}")
    return [str(p) for p in sorted(dirs, key=lambda p: p.name)]


def peak_memory_mb():
    """Peak memory of this process so far, in MB: {"rss": ..., "commit": ...}.

    rss is the peak resident set (Linux/macOS ru_maxrss, Windows peak working
    set). On Windows the working set can be smaller than what was allocated,
    because Windows pages part of it out, so "commit" (peak private bytes) is
    also given there and is the safer number. Values are None if unknown.
    """
    out = {"rss": None, "commit": None}
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.WinDLL("kernel32")
            psapi = ctypes.WinDLL("psapi")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC),
                                                   wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                out["rss"] = pmc.PeakWorkingSetSize / 2 ** 20
                out["commit"] = pmc.PeakPagefileUsage / 2 ** 20
            return out
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out["rss"] = peak / 2 ** 20 if sys.platform == "darwin" else peak / 2 ** 10  # bytes vs KB
    except Exception:
        pass
    return out


def format_memory(m):
    if m["rss"] is None:
        return "unknown"
    txt = f"{m['rss']:.0f} MB"
    if m["commit"] is not None:
        txt += f" (peak committed {m['commit']:.0f} MB)"
    return txt


def load_district(district_dir: str | Path, resample: int = 1):
    """Read one district: flow tensor, adjacency, and (if present) the flow scaler.

    Returns (tensor, adj, scaler_or_None).
    """
    d = Path(district_dir)

    flow_path = _find(d, FLOW_FILES)
    tensor = _stream_npz_3d(flow_path, resample)              # (T, N, F), never full-res
    if tensor is None:
        tensor = _pick_3d_array(np.load(flow_path))
        tensor = resample_tensor(tensor, resample)
    N = tensor.shape[1]

    # Adjacency: use a file if present, else build from metadata coordinates.
    adj_path = _find(d, ADJ_FILES, required=False)
    if adj_path is not None:
        adj = _pick_square_array(np.load(adj_path), N)
    else:
        meta_path = _find(d, META_FILES, required=False)
        coords = _read_latlng(np.load(meta_path, allow_pickle=True)) if meta_path else None
        if coords is None:
            raise FileNotFoundError(
                f"{d}: no adjacency file and no lat/lng in metadata to build one"
            )
        adj = build_adjacency_from_coords(*coords)

    if adj.shape[0] != N:
        raise ValueError(f"adjacency N={adj.shape[0]} != tensor N={N} in {d}")

    # Flow scaler from info.json (flow is already z-scored upstream).
    scaler = None
    info_path = _find(d, INFO_FILES, required=False)
    if info_path is not None:
        info = json.loads(Path(info_path).read_text())
        norm = info.get("flow_normalization") or info.get("normalization") or {}
        if "mean" in norm and "std" in norm:
            scaler = Scaler(mean=float(norm["mean"]), std=float(norm["std"]))

    return tensor, adj.astype(np.float32), scaler


def _pick_square_array(npz, n):
    for k in npz.files:
        a = npz[k]
        if getattr(a, "ndim", 0) == 2 and a.shape[0] == a.shape[1] == n:
            return a.astype(np.float32)
    # fall back to first 2D array
    for k in npz.files:
        a = npz[k]
        if getattr(a, "ndim", 0) == 2:
            return a.astype(np.float32)
    raise ValueError(f"no square adjacency found in npz (keys: {list(npz.files)})")


def normalise_adjacency(adj: np.ndarray) -> np.ndarray:
    """D^-1/2 (A + I) D^-1/2, in numpy. Mirrors the torch helper in stgnn.py."""
    a = adj + np.eye(adj.shape[0], dtype=adj.dtype)
    deg = a.sum(1)
    dinv = np.zeros_like(deg)
    nz = deg > 0
    dinv[nz] = deg[nz] ** -0.5
    return dinv[:, None] * a * dinv[None, :]


def prepare_all_districts(district_dirs, lookback=LOOKBACK, horizon=HORIZON, lazy=False, resample=1):
    """Numpy-only. Returns a list of per-client dicts (no torch needed).

    lazy=False materialises all windows (fine for small/synthetic data).
    lazy=True returns LazyWindows that cut windows on demand (use for the real
    full-size districts, which would otherwise need ~14 GB of RAM).
    """
    prep_fn = prepare_district_lazy if lazy else prepare_district
    clients = []
    for dd in district_dirs:
        tensor, adj, scaler = load_district(dd, resample=resample)
        prep = prep_fn(tensor, lookback, horizon, scaler=scaler)
        clients.append(
            {
                "name": Path(dd).name,
                "train": prep["train"],
                "val": prep["val"],
                "test": prep["test"],
                "scaler": prep["scaler"],
                "adj_mask": (adj > 0).astype(np.float32),
                "adj_norm": normalise_adjacency(adj).astype(np.float32),
                "n_nodes": tensor.shape[1],
                "n_features": tensor.shape[2],
            }
        )
    return clients


# ---------------------------------------------------------------------------
# torch layer (lazy import). Builds DataLoaders + per-client adjacency tensors.
# ---------------------------------------------------------------------------

def build_torch_partitions(clients, batch_size=64, with_test=False):
    """Returns (partitions, adjacencies), both index-aligned with `clients`.

    Handles both materialised splits ((X, Y) arrays) and LazyWindows (which cut
    each window on demand, keeping memory flat for large districts).
    """
    import torch
    from torch.utils.data import DataLoader, Dataset, TensorDataset

    from .windowing import LazyWindows

    class LazyDataset(Dataset):
        def __init__(self, lw: LazyWindows):
            self.lw = lw

        def __len__(self):
            return len(self.lw)

        def __getitem__(self, i):
            X, Y = self.lw.get(i)
            return torch.from_numpy(X), torch.from_numpy(Y)

    def loader(split, shuffle):
        if isinstance(split, LazyWindows):
            ds = LazyDataset(split)
        else:
            X, Y = split
            ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(Y))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    partitions, adjacencies, tests = [], [], []
    for c in clients:
        partitions.append((loader(c["train"], True), loader(c["val"], False)))
        adjacencies.append(
            (torch.from_numpy(c["adj_mask"]), torch.from_numpy(c["adj_norm"]))
        )
        if with_test:
            tests.append(loader(c["test"], False))
    if with_test:
        return partitions, adjacencies, tests
    return partitions, adjacencies
