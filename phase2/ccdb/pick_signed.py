"""Signed coefficient search for traffic_signed: the candidate sets, and the pick.

The candidates are the ones colab_week3_aggregators.ipynb uses: 6 sets of
(alpha, beta, gamma, delta, epsilon, eta) drawn with np.random.default_rng(0),
uniform in [-1.5, 1.5], written with 3 decimals. run_signed_search.sbatch runs
set i (validation split) and asks this script for it:

    python ccdb/pick_signed.py --coef-for 3

After the search, pick the set with the lowest validation MAE:

    python ccdb/pick_signed.py                      # $SCRATCH/fedkan/results_week3/coef_search
    python ccdb/pick_signed.py path/to/coef_search --out path/to/best_signed_coef.json

This writes best_signed_coef.json ({"coef", "set", "val_mae", "floor", "temp"}, the
format run_week3_4d.sbatch and run_9districts.sbatch read) and search.txt (the
table, for summarize.py --append) next to the search folder, and prints the table.
It stops with an error if any set is missing or was not a signed run on the val
split, so the jobs that wait on it never start from a partial search.
Only numpy is needed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

SEARCH_N = 6
SEARCH_SEED = 0
LOW, HIGH = -1.5, 1.5


def signed_sets(n=SEARCH_N, seed=SEARCH_SEED):
    """The candidate coefficient strings, exactly as the week 3 notebook builds them."""
    rng = np.random.default_rng(seed)
    return [",".join(f"{c:.3f}" for c in rng.uniform(LOW, HIGH, 6)) for _ in range(n)]


def head_label(a):
    if a.get("head") == "taylor":
        name = f"taylor_o{a['taylor_order']}_h{a['kan_hidden']}"
    else:
        name = f"{a.get('head')}_h{a['kan_hidden']}"
    return name if a.get("model", "stgnn") == "stgnn" else f"{a['model']}_{name}"


def pick(folder, n=SEARCH_N, seed=SEARCH_SEED):
    """Check the n search results and rank them. Returns (rows sorted by val MAE, args of s0)."""
    sets = signed_sets(n, seed)
    rows, missing, bad = [], [], []
    first = None
    for i, coef in enumerate(sets):
        path = Path(folder) / f"s{i}.json"
        if not path.exists():
            missing.append(path.name)
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        a = r["args"]
        if r["final"]["split"] != "val":
            bad.append(f"s{i} was scored on {r['final']['split']}, not val")
        if not a.get("agg_signed") or a.get("agg") != "traffic":
            bad.append(f"s{i} was not a signed traffic run")
        if not np.allclose(a["agg_coef"], [float(x) for x in coef.split(",")]):
            bad.append(f"s{i} used coef {a['agg_coef']}, expected {coef}")
        if first is None:
            first = r
        elif (a["agg_floor"], a["agg_temp"], a["rounds"], a["seed"], r["clients"]) != (
                first["args"]["agg_floor"], first["args"]["agg_temp"], first["args"]["rounds"],
                first["args"]["seed"], first["clients"]):
            bad.append(f"s{i} has different floor / temperature / rounds / seed / districts from the others")
        m = r["final"]["fp32"]
        rows.append((m["mae"], i, coef, m, r["agg"]["traffic_weights"]))
    if missing or bad:
        msg = []
        if missing:
            msg.append(f"missing in {folder}: {', '.join(missing)}")
        msg += bad
        raise SystemExit("cannot pick the signed coefficients:\n  " + "\n  ".join(msg))
    rows.sort()
    return rows, first


def table(rows, first, traffic_coef=None):
    a = first["args"]
    lines = [f"Signed coefficient search: {head_label(a)}, seed {a['seed']}, {a['rounds']} rounds, "
             f"floor {a['agg_floor']:g}, T {a['agg_temp']:g}, scored on val",
             f"{'set':5}{'alpha,beta,gamma,delta,epsilon,eta':44}{'val MAE':>9}{'RMSE':>8}"
             f"{'MAPE%':>8}{'R2':>7}   weights before floor ({', '.join(first['clients'])})"]
    for mae, i, coef, m, tw in rows:
        lines.append(f"{'s' + str(i):5}{coef:44}{mae:>9.3f}{m['rmse']:>8.3f}{m['mape']:>8.2f}"
                     f"{m['r2']:>7.3f}   " + " ".join(f"{x:.3f}" for x in tw))
    lines.append(f"best: s{rows[0][1]} = {rows[0][2]}")
    if traffic_coef:
        lines.append(f"traffic / traffic_penalize use the week 2 coefficients {traffic_coef}")
    return lines


def main():
    fedkan = Path(os.environ.get("FEDKAN") or Path(os.environ.get("SCRATCH", ".")) / "fedkan")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", nargs="?", default=str(fedkan / "results_week3" / "coef_search"))
    p.add_argument("--out", default="", help="default: <folder>/../best_signed_coef.json")
    p.add_argument("--traffic-coef-json", default=str(fedkan / "results_week2" / "best_coef.json"),
                   help="only quoted in search.txt")
    p.add_argument("--n", type=int, default=SEARCH_N)
    p.add_argument("--seed", type=int, default=SEARCH_SEED)
    p.add_argument("--coef-for", type=int, default=None, metavar="I",
                   help="print candidate set I and exit (used by run_signed_search.sbatch)")
    args = p.parse_args()

    if args.coef_for is not None:
        sets = signed_sets(args.n, args.seed)
        if not 0 <= args.coef_for < len(sets):
            p.error(f"--coef-for must be in 0..{len(sets) - 1}")
        print(sets[args.coef_for])
        return

    rows, first = pick(args.folder, args.n, args.seed)
    traffic_coef = None
    if Path(args.traffic_coef_json).exists():
        traffic_coef = json.loads(Path(args.traffic_coef_json).read_text())["coef"]
    lines = table(rows, first, traffic_coef)

    out = Path(args.out or Path(args.folder).resolve().parent / "best_signed_coef.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    best = rows[0]
    out.write_text(json.dumps({"coef": best[2], "set": f"s{best[1]}", "val_mae": best[0],
                               "floor": first["args"]["agg_floor"],
                               "temp": first["args"]["agg_temp"]}, indent=2), encoding="utf-8")
    (out.parent / "search.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nsaved {out}\nsaved {out.parent / 'search.txt'}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    main()
