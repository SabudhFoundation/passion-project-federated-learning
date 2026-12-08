"""Build summary.txt from a folder of run_federated_local.py result files.

    python ccdb/summarize.py $SCRATCH/fedkan/results_9d
    python ccdb/summarize.py results_week3 --out results_week3/summary.txt --append search.txt

Every *.json in the folder with a "final" entry is one run. Runs are grouped by
file name with the trailing _s<seed> removed (taylor_o1_h64_fedavg_s0.json and
..._s1.json are one group), and each group is reported as mean ± sample std over
its seeds: overall, per forecast step and per district (MAE, RMSE, MAPE, R2),
plus the aggregation weights, local step counts and async staleness.
Only numpy is needed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

METRICS = (("mae", "MAE"), ("rmse", "RMSE"), ("mape", "MAPE%"), ("r2", "R2"))
AGG_ORDER = ("fedavg", "fedprox", "fedyogi", "fednova", "traffic", "traffic_penalize",
             "traffic_signed")
MODE_ORDER = ("sync", "buffered", "staleness")
SEED_RE = re.compile(r"_s(\d+)$")


def agg_name(run):
    """fedavg / fedprox / fedyogi / fednova / traffic / traffic_penalize / traffic_signed."""
    a = run["args"]
    if a["agg"] != "traffic":
        return a["agg"]
    if a.get("agg_signed"):
        return "traffic_signed"
    if a.get("agg_penalize_instability"):
        return "traffic_penalize"
    return "traffic"


def ms(xs, fmt="{:.2f}"):
    xs = np.asarray(xs, dtype=float)
    sd = xs.std(ddof=1) if len(xs) > 1 else 0.0
    return f"{fmt.format(xs.mean())} ± {fmt.format(sd)}"


def load_runs(folder):
    groups = {}
    for path in sorted(Path(folder).glob("*.json")):
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            print(f"skip {path.name}: {e}", file=sys.stderr)
            continue
        if not isinstance(run, dict) or "final" not in run or "args" not in run:
            continue
        label = SEED_RE.sub("", path.stem)
        groups.setdefault(label, []).append(run)
    for runs in groups.values():
        runs.sort(key=lambda r: r["args"].get("seed", 0))
    return groups


def sort_key(item):
    label, runs = item
    a = runs[0]["args"]
    agg = agg_name(runs[0])
    mode = a.get("mode", "sync")
    return (a.get("model", "stgnn") != "stgnn", a.get("head", ""), AGG_ORDER.index(agg) if agg in AGG_ORDER else 99,
            MODE_ORDER.index(mode) if mode in MODE_ORDER else 99, label)


def summarize(folder, title=None):
    groups = dict(sorted(load_runs(folder).items(), key=sort_key))
    if not groups:
        return f"no result files in {folder}"
    w = max(32, max(len(k) for k in groups) + 2)
    lines = [title or f"Summary of {folder}", ""]

    # what was run
    lines += ["Runs", f"{'run':{w}}{'seeds':>10}  {'split':6}{'rounds':>7}  details"]
    warn = []
    for label, runs in groups.items():
        a = runs[0]["args"]
        seeds = ",".join(str(r["args"].get("seed")) for r in runs)
        splits = {r["final"]["split"] for r in runs}
        clients = {tuple(r["clients"]) for r in runs}
        if len(splits) > 1:
            warn.append(f"{label}: mixed eval splits {sorted(splits)}")
        if len(clients) > 1:
            warn.append(f"{label}: runs have different client lists")
        d = [agg_name(runs[0]), f"mode {a.get('mode', 'sync')}"]
        if a.get("model", "stgnn") != "stgnn":
            d.insert(0, f"model {a['model']} (no graph layers)")
        if a["agg"] == "traffic":
            d.append("coef " + ",".join(f"{c:g}" for c in a["agg_coef"]))
            d.append(f"floor {a['agg_floor']:g}")
            if a.get("agg_signed"):
                d.append(f"T {a['agg_temp']:g}")
        if a["agg"] == "fedprox":
            d.append(f"mu {a['prox_mu']:g}")
        if a["agg"] == "fedyogi":
            d.append(f"eta {a['server_lr']:g} b1 {a['beta1']:g} b2 {a['beta2']:g} "
                     f"tau {a['tau']:g}")
        if a.get("mode", "sync") != "sync":
            d.append(f"buffer {a['buffer_size']}")
            lr = (runs[0].get("async") or {}).get("server_lr")
            d.append(f"server lr {lr:.3g}" if lr is not None else "server lr 1 (v8)")
        arch = runs[0].get("model_fix")
        if a.get("model", "stgnn") == "stgnn" and arch is None:
            d.append("v8 STGNN (no GAT self-loops, no input skip)")
        lines.append(f"{label:{w}}{seeds:>10}  {'/'.join(sorted(splits)):6}"
                     f"{a['rounds']:>7}  " + ", ".join(d))
    if warn:
        lines += ["", "WARNINGS"] + [f"  {x}" for x in warn]

    split = "/".join(sorted({r["final"]["split"] for rs in groups.values() for r in rs}))
    lines += ["", f"Overall ({split} split, fp32, mean ± sample std over seeds)",
              f"{'run':{w}}{'n':>3}" + "".join(f"{m:>18}" for _, m in METRICS)]
    for label, runs in groups.items():
        fin = [r["final"]["fp32"] for r in runs]
        lines.append(f"{label:{w}}{len(runs):>3}"
                     + "".join(f"{ms([f[k] for f in fin]):>18}" for k, _ in METRICS))

    lines += ["", "Overall with the int8 head",
              f"{'run':{w}}{'n':>3}" + "".join(f"{m:>18}" for _, m in METRICS)]
    for label, runs in groups.items():
        fin = [r["final"]["int8_head"] for r in runs]
        lines.append(f"{label:{w}}{len(runs):>3}"
                     + "".join(f"{ms([f[k] for f in fin]):>18}" for k, _ in METRICS))

    n_steps = len(next(iter(groups.values()))[0]["final"]["fp32"]["steps"])
    step_min = 15 * next(iter(groups.values()))[0]["args"].get("resample", 3) // 3
    for key, name in METRICS:
        lines += ["", f"{name} by forecast step",
                  f"{'run':{w}}" + "".join(f"{f'{step_min * (h + 1)} min':>18}"
                                           for h in range(n_steps))]
        for label, runs in groups.items():
            lines.append(f"{label:{w}}" + "".join(
                f"{ms([r['final']['fp32']['steps'][h][key] for r in runs]):>18}"
                for h in range(n_steps)))

    clients = []
    for runs in groups.values():
        for c in runs[0]["clients"]:
            if c not in clients:
                clients.append(c)
    short = [c.replace("district_", "d") for c in clients]
    for key, name in METRICS:
        lines += ["", f"{name} by district",
                  f"{'run':{w}}" + "".join(f"{c:>16}" for c in short)]
        for label, runs in groups.items():
            per = [{c["name"]: c for c in r["final"]["fp32"]["per_client"]} for r in runs]
            cells = []
            for c in clients:
                vals = [p[c][key] for p in per if c in p]
                cells.append(f"{ms(vals):>16}" if vals else f"{'-':>16}")
            lines.append(f"{label:{w}}" + "".join(cells))

    lines += ["", "Mean aggregation weight per district (over rounds and seeds)",
              f"{'run':{w}}" + "".join(f"{c:>9}" for c in short)]
    for label, runs in groups.items():
        rows = {}
        for r in runs:
            for rd in r["rounds"]:
                for c, x in zip(r["clients"], rd.get("agg_weights", [])):
                    rows.setdefault(c, []).append(x)
        lines.append(f"{label:{w}}" + "".join(
            f"{np.mean(rows[c]):>9.3f}" if c in rows else f"{'-':>9}" for c in clients))

    lines += ["", "Local steps per district per round (min-max over rounds and seeds; "
                  "FedNova = FedAvg when these are all equal)",
              f"{'run':{w}}" + "".join(f"{c:>9}" for c in short) + f"{'tau_eff':>10}"]
    for label, runs in groups.items():
        rows, taus = {}, []
        for r in runs:
            for rd in r["rounds"]:
                for c, x in zip(r["clients"], rd.get("local_steps", [])):
                    rows.setdefault(c, []).append(x)
                if "tau_eff" in rd:
                    taus.append(rd["tau_eff"])
        if not rows:
            continue

        def rng(v):
            return f"{min(v)}" if min(v) == max(v) else f"{min(v)}-{max(v)}"

        lines.append(f"{label:{w}}" + "".join(
            f"{rng(rows[c]):>9}" if c in rows else f"{'-':>9}" for c in clients)
            + (f"{np.mean(taus):>10.1f}" if taus else f"{'':>10}"))

    async_rows = [(label, runs) for label, runs in groups.items()
                  if runs[0]["args"].get("mode", "sync") != "sync"]
    if async_rows:
        lines += ["", "Async runs",
                  f"{'run':{w}}{'aggregations':>14}{'mean stale':>12}{'max stale':>11}"
                  "  updates per district"]
        for label, runs in async_rows:
            a = [r["async"] for r in runs]
            lines.append(f"{label:{w}}{np.mean([x['aggregations'] for x in a]):>14.0f}"
                         f"{ms([x['mean_staleness'] for x in a]):>12}"
                         f"{max(x['max_staleness'] for x in a):>11}  "
                         + " ".join(str(u) for u in a[0].get("updates_per_client", [])))

    mem = []
    for label, runs in groups.items():
        for r in runs:
            m = r.get("memory", {}).get("end") or {}
            if m.get("rss") is not None:
                mem.append(m["rss"])
    if mem:
        lines += ["", f"Peak RSS over the runs: max {max(mem):.0f} MB, "
                      f"median {np.median(mem):.0f} MB"]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder")
    p.add_argument("--out", default="", help="default: <folder>/summary.txt")
    p.add_argument("--title", default="")
    p.add_argument("--append", default="", help="text file appended to the summary")
    args = p.parse_args()
    text = summarize(args.folder, args.title or None)
    if args.append and Path(args.append).exists():
        text += "\n\n" + Path(args.append).read_text(encoding="utf-8")
    out = Path(args.out or Path(args.folder) / "summary.txt")
    out.write_text(text + "\n", encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")   # consoles without UTF-8 (the file is UTF-8)
    print(text)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
