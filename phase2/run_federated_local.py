"""Run federated training across districts with FedAvg, FedProx, FedYogi, FedNova or
traffic-aware aggregation, with the FC, B-spline KAN or Taylor KAN head."""

from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

from src.federated.baselines import (
    YOGI_BETA1,
    YOGI_BETA2,
    YOGI_SERVER_LR,
    YOGI_TAU,
    FedYogiServer,
    fednova_aggregate,
    local_train,
)
from src.federated.sim_intermittency import ClientDelays
from src.federated.strategy_buffered_async import (
    BUFFERED,
    STALENESS,
    SYNC,
    BufferedAsyncAggregator,
    async_server_lr,
    run_async,
)
from src.federated.traffic_aggregation import (
    METRICS,
    aggregation_weights,
    async_weight_fn,
    client_metrics,
    metric_matrix,
    parse_coef,
)

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data_synth",
                   help="folder of district_* subfolders, or several comma-separated "
                        "folders (e.g. data_real,data_hold for all 9 districts)")
    p.add_argument("--model", choices=["stgnn", "gru"], default="stgnn",
                   help="stgnn = GAT -> GCN -> GRU -> head; gru = GRU -> head with no graph "
                        "layers (baseline; the adjacency is loaded but not used)")
    p.add_argument("--head", choices=["fc", "taylor", "bspline"], default="fc")
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--taylor-order", type=int, default=2)
    p.add_argument("--grid-size", type=int, default=8, help="B-spline head only")
    p.add_argument("--spline-order", type=int, default=3, help="B-spline head only")
    p.add_argument("--kan-hidden", type=int, default=64, help="hidden width of every head")
    p.add_argument("--eval-split", choices=["val", "test"], default="val",
                   help="split scored after the final round (val is scored every round)")
    p.add_argument("--mape-min", type=float, default=1.0,
                   help="MAPE skips targets below this many vehicles (avoids divide by ~0)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--out", default="", help="optional path to save round results as json")
    p.add_argument("--resample", type=int, default=1,
                   help="merge every k steps (3 = 15-min data, like Phase 1)")
    p.add_argument("--max-batches", "--max-train-batches", dest="max_batches", type=int, default=0,
                   help="cap train batches per client per epoch (0 = all); bounds the "
                        "length of a round when there are many or large districts")
    p.add_argument("--max-val-batches", type=int, default=0,
                   help="cap val batches per client when scoring (0 = all)")
    p.add_argument("--agg", choices=["fedavg", "fedprox", "fedyogi", "fednova", "traffic"],
                   default="fedavg",
                   help="fedavg = weight by training examples; fedprox = FedAvg + proximal "
                        "local loss; fedyogi = server Yogi step on the averaged update; "
                        "fednova = updates normalised by local steps; traffic = Kaur et al. "
                        "2026 traffic-aware weights (see README_PHASE2.md)")
    p.add_argument("--prox-mu", type=float, default=0.01,
                   help="fedprox only: local loss + (mu/2) ||w - w_global||^2")
    p.add_argument("--server-lr", type=float, default=YOGI_SERVER_LR,
                   help="fedyogi only: server learning rate eta")
    p.add_argument("--beta1", type=float, default=YOGI_BETA1, help="fedyogi only")
    p.add_argument("--beta2", type=float, default=YOGI_BETA2, help="fedyogi only")
    p.add_argument("--tau", type=float, default=YOGI_TAU,
                   help="fedyogi only: adaptivity tau (v starts at tau^2)")
    p.add_argument("--gat", choices=["dense", "neighbors"], default="dense",
                   help="GAT layer: dense (B,N,N) attention, or the same attention over a "
                        "neighbour list (needed for the large districts 4, 7, 8, 11, 12)")
    p.add_argument("--agg-coef", type=parse_coef, default=[1.0] * 6,
                   help="traffic agg only: alpha,beta,gamma,delta,epsilon,eta of Eq. 14, "
                        "paired with V,sigma,mu,R,Phi,Psi. Negative values need --agg-signed "
                        "and the --agg-coef=... form")
    p.add_argument("--agg-signed", action="store_true",
                   help="traffic agg only: allow negative coefficients and map scores to "
                        "weights with a FedAvg-tilted softmax instead of dividing by the sum")
    p.add_argument("--agg-temp", type=float, default=1.0,
                   help="traffic agg with --agg-signed: softmax temperature (> 0)")
    p.add_argument("--agg-floor", type=float, default=0.1,
                   help="traffic agg only: final weight = (1-floor)*traffic + floor*fedavg")
    p.add_argument("--agg-penalize-instability", action="store_true",
                   help="traffic agg only: score sigma and Psi as (1 - normalised value), so "
                        "unstable clients get less weight (the paper's text; its Eq. 14 rewards them)")
    p.add_argument("--mode", choices=[SYNC, BUFFERED, STALENESS], default=SYNC,
                   help="sync = one aggregation per round over all clients; buffered = async, "
                        "aggregate every --buffer-size updates; staleness = buffered with stale "
                        "updates discounted by (1+s)^-alpha. Async modes train rounds x clients "
                        "updates in total, the same as sync (see README_PHASE2.md)")
    p.add_argument("--buffer-size", type=int, default=2,
                   help="async only: aggregate once this many updates have landed")
    p.add_argument("--staleness-alpha", type=float, default=0.5,
                   help="staleness mode only: weight discount (1+s)^-alpha")
    p.add_argument("--async-server-lr", type=float, default=None,
                   help="async only: server learning rate eta, global <- global + eta * "
                        "(weighted mean of the buffered client deltas), as in FedBuff. "
                        "Default: buffer_size / (2 * n_clients), so each update moves the "
                        "global by half the share it gets in a sync round. 1.0 is the "
                        "undamped v8 rule, which diverged on 9 districts (see README_PHASE2.md)")
    p.add_argument("--delay-spread", type=float, default=0.5,
                   help="async only: client speeds b_k ~ LogNormal(0, spread), mean 1")
    p.add_argument("--delay-jitter", type=float, default=0.2,
                   help="async only: each update takes b_k * LogNormal(0, jitter)")
    args = p.parse_args()
    if args.buffer_size < 1:
        p.error("--buffer-size must be >= 1")
    if args.async_server_lr is not None and not 0 < args.async_server_lr <= 1:
        p.error("--async-server-lr must be in (0, 1]")
    if args.staleness_alpha < 0:
        p.error("--staleness-alpha must be >= 0")
    if any(c < 0 for c in args.agg_coef) and not args.agg_signed:
        p.error("negative --agg-coef values need --agg-signed")
    if args.agg_temp <= 0:
        p.error("--agg-temp must be > 0")
    if args.prox_mu < 0:
        p.error("--prox-mu must be >= 0")
    if args.agg in ("fedyogi", "fednova") and args.mode != SYNC:
        p.error(f"--agg {args.agg} is a synchronous server rule; use --mode sync")
    return args

def run_async_training(args, Z, global_sd, train_local, n_clients, set_state, global_model,
                       log_round, device):
    """Buffered or staleness-weighted async training (see run_async and README_PHASE2.md).

    Trains args.rounds * n_clients client updates in total, the same budget as sync.
    The val split is scored each time the applied updates pass another multiple of
    n_clients ("round equivalents"), so history has the same length as in sync.
    Returns (final global state dict, info dict for the json).
    """
    import torch

    keys = list(global_sd)
    dtypes = {k: global_sd[k].dtype for k in keys}

    def to_numpy(sd):
        return [sd[k].detach().cpu().numpy() for k in keys]

    def to_state(arrs):
        return {k: torch.from_numpy(np.asarray(a)).to(device=device, dtype=dtypes[k])
                for k, a in zip(keys, arrs)}

    weight_fn = None
    if args.agg == "traffic":
        # Same weights as sync traffic, computed over the updates in the buffer, with
        # R_k replaced by each update's staleness, so fresher updates score higher.
        weight_fn = async_weight_fn(Z, args.agg_coef, args.agg_floor,
                                    penalize_instability=args.agg_penalize_instability,
                                    signed=args.agg_signed, temperature=args.agg_temp)

    delays = ClientDelays(n_clients, seed=args.seed, spread=args.delay_spread,
                          jitter=args.delay_jitter)
    server_lr = async_server_lr(args.async_server_lr, args.buffer_size, n_clients)
    agg = BufferedAsyncAggregator(mode=args.mode, buffer_size=args.buffer_size,
                                  staleness_alpha=args.staleness_alpha, weight_fn=weight_fn,
                                  server_lr=server_lr)
    agg.initialise(to_numpy(global_sd))
    total = args.rounds * n_clients
    print(f"async {args.mode}: {total} updates, buffer {args.buffer_size}, server lr {server_lr:.4g}"
          + (f", alpha {args.staleness_alpha}" if args.mode == STALENESS else "")
          + " | client base times " + " ".join(f"{b:.2f}" for b in delays.base) + "\n", flush=True)

    trained = 0

    def train(c, params):
        nonlocal trained
        state, n, _steps = train_local(c, to_state(params))
        trained += 1
        print(f"  update {trained}/{total}: client {c + 1}/{n_clients} trained from v{agg.version}",
              flush=True)
        return to_numpy(state), n

    last_round = 0
    window_start = 0

    def weight_share(entries):
        """Mean over aggregations of each client's total weight in that aggregation."""
        share = np.zeros(n_clients)
        for e in entries:
            for c, w in zip(e["clients"], e["weights"]):
                share[c] += w
        return (share / max(len(entries), 1)).tolist()

    def on_aggregate(a):
        nonlocal last_round, window_start
        e = a.aggregation_log[-1]
        print(f"  agg {e['index'] + 1} -> v{a.version} at t={e['time']:.2f} | clients "
              f"{[c + 1 for c in e['clients']]} | staleness {e['staleness']} | weights "
              + " ".join(f"{w:.3f}" for w in e["weights"]), flush=True)
        rnd = a.n_updates_applied // n_clients
        if rnd > last_round:
            set_state(global_model, to_state(a.get_global()))
            window = a.aggregation_log[window_start:]
            log_round(rnd, {"agg_weights": weight_share(window),
                            "updates": a.n_updates_applied,
                            "aggregations": a.n_aggregations,
                            "sim_time": e["time"],
                            "mean_staleness": float(np.mean(a.staleness_log))})
            last_round = rnd
            window_start = len(a.aggregation_log)

    updates = run_async(agg, n_clients, total, delays, train, on_aggregate)
    final_sd = to_state(agg.get_global())
    set_state(global_model, final_sd)

    s = agg.summary()
    counts = np.bincount([u["client"] for u in updates], minlength=n_clients).tolist()
    info = {
        "mode": args.mode,
        "buffer_size": args.buffer_size,
        "server_lr": server_lr,
        "staleness_alpha": args.staleness_alpha if args.mode == STALENESS else None,
        "delay_spread": args.delay_spread,
        "delay_jitter": args.delay_jitter,
        "client_base_time": delays.base.tolist(),
        "total_updates": total,
        "aggregations": s["aggregations"],
        "mean_staleness": s["mean_staleness"],
        "max_staleness": s["max_staleness"],
        "updates_per_client": counts,
        "weight_share_per_client": weight_share(agg.aggregation_log),
        "sim_time_end": updates[-1]["time"],
        "updates": updates,
        "aggregation_log": agg.aggregation_log,
    }
    print(f"\nasync {args.mode} | {s['aggregations']} aggregations | staleness mean "
          f"{s['mean_staleness']:.2f} max {s['max_staleness']} | updates per client {counts} | "
          f"sim time {info['sim_time_end']:.2f}")
    return final_sd, info


def main():
    args = get_args()

    import torch
    import torch.nn as nn

    from src.data.district_data import (
        build_torch_partitions,
        find_district_dirs,
        format_memory,
        peak_memory_mb,
        prepare_all_districts,
    )
    from src.models.stgnn import MODELS, neighbor_list

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    try:
        dirs = find_district_dirs(args.data)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"{e} (run scripts/make_synthetic_districts.py for synthetic data)")

    t_load = time.time()
    clients_np = prepare_all_districts(dirs, lazy=True, resample=args.resample)  # lazy keeps memory flat on real data
    partitions, adjacencies, test_loaders = build_torch_partitions(
        clients_np, args.batch_size, with_test=True)
    if args.gat == "neighbors":
        adjacencies = [(tuple(t.to(device) for t in neighbor_list(m)), n.to(device))
                       for m, n in adjacencies]
    else:
        adjacencies = [(m.to(device), n.to(device)) for m, n in adjacencies]
    n_features = clients_np[0]["n_features"]

    def tensor_mb(lw):
        t = lw.tensor if lw.tensor.base is None else lw.tensor.base
        return t.nbytes / 2 ** 20

    memory = {"after_load": peak_memory_mb(),
              "district_tensors_mb": sum(tensor_mb(c["train"]) for c in clients_np)}
    print(f"loaded {len(dirs)} districts in {time.time() - t_load:.0f} s: "
          + ", ".join(f"{c['name']} (N={c['n_nodes']})" for c in clients_np))
    print(f"peak RSS after loading: {format_memory(memory['after_load'])} | "
          f"district tensors: {memory['district_tensors_mb']:.0f} MB", flush=True)

    # One global model. Head-independent params are what FedAvg averages.
    def new_model():
        return MODELS[args.model](
            n_nodes=clients_np[0]["n_nodes"],   # only used to size head input; N-agnostic otherwise
            in_features=n_features,
            head=args.head,
            taylor_order=args.taylor_order,
            grid_size=args.grid_size,
            spline_order=args.spline_order,
            horizon=5,
            kan_hidden=(args.kan_hidden,),
        ).to(device)

    global_model = new_model()
    print(f"Model={args.model}  |  Head={args.head}  |  head params: {global_model.head_params():,}  "
          f"|  total params: {global_model.n_params():,}")
    print(f"Clients: {len(partitions)}  |  rounds: {args.rounds}  |  "
          f"resample: {args.resample}  |  batch: {args.batch_size}  |  device: {device}  |  "
          f"agg: {args.agg}{' (penalize instability)' if args.agg_penalize_instability else ''}"
          f"{f' (signed, T={args.agg_temp})' if args.agg == 'traffic' and args.agg_signed else ''}  |  "
          f"mode: {args.mode}  |  gat: {args.gat}\n")

    # Traffic-aware agg: client metrics from the training split only. The training
    # data is fixed, so the metrics (and weights) are the same every round.
    agg_info = {"mode": args.agg}
    if args.agg == "traffic":
        raw = [client_metrics(c["train"], c["scaler"]) for c in clients_np]
        Z = metric_matrix(raw)
        agg_info.update({"coef": args.agg_coef, "floor": args.agg_floor,
                         "penalize_instability": args.agg_penalize_instability,
                         "signed": args.agg_signed,
                         "temperature": args.agg_temp if args.agg_signed else None,
                         "metric_names": list(METRICS), "metrics": Z.tolist()})
        if args.mode != SYNC:
            # async: R is replaced per update by its staleness (see run_async_training)
            agg_info["recency"] = "staleness"
        print("traffic agg metrics (train split): " + "  ".join(f"{m:>9}" for m in METRICS))
        for c, row in zip(clients_np, Z):
            print(f"  {c['name']:30}" + "  ".join(f"{v:9.3f}" for v in row))
        print()
    elif args.agg == "fedprox":
        agg_info["prox_mu"] = args.prox_mu
    elif args.agg == "fedyogi":
        agg_info.update({"server_lr": args.server_lr, "beta1": args.beta1,
                         "beta2": args.beta2, "tau": args.tau})
    memory["after_metrics"] = peak_memory_mb()

    def get_state(m):
        return {k: v.detach().clone() for k, v in m.state_dict().items()}

    def set_state(m, sd):
        m.load_state_dict(sd)

    def evaluate(model, loader, adj_mask, adj_norm, scaler):
        model.eval()
        P, T = [], []
        with torch.no_grad():
            for bi, (xb, yb) in enumerate(loader):
                if args.max_val_batches and bi >= args.max_val_batches:
                    break
                out = model(xb.to(device), adj_mask, adj_norm)
                P.append(out.cpu().numpy())
                T.append(yb.numpy())
        # (windows, sensors, horizon) in vehicle counts
        p = scaler.inverse_transform(np.concatenate(P))
        t = scaler.inverse_transform(np.concatenate(T))
        overall = metrics(p.ravel(), t.ravel())
        steps = []
        for h in range(p.shape[-1]):
            steps.append(metrics(p[..., h].ravel(), t[..., h].ravel()))
        overall["steps"] = steps
        return overall

    def metrics(p, t):
        err = p - t
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        keep = t >= args.mape_min
        mape = float(np.mean(np.abs(err[keep]) / t[keep]) * 100)
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((t - t.mean()) ** 2))
        if ss_tot > 0:
            r2 = 1.0 - ss_res / ss_tot
        else:
            r2 = 0.0
        return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2}

    def average(results):
        """Plain average over clients, overall and per forecast step."""
        out = {}
        for k in ("mae", "rmse", "mape", "r2"):
            out[k] = float(np.mean([r[k] for r in results]))
        steps = []
        for h in range(len(results[0]["steps"])):
            step = {}
            for k in ("mae", "rmse", "mape", "r2"):
                step[k] = float(np.mean([r["steps"][h][k] for r in results]))
            steps.append(step)
        out["steps"] = steps
        return out

    def score(model, loaders):
        results = []
        for ci, loader in enumerate(loaders):
            adj_mask, adj_norm = adjacencies[ci]
            results.append(evaluate(model, loader, adj_mask, adj_norm, clients_np[ci]["scaler"]))
        out = average(results)
        # per-district scores as well, so a client hurt by the aggregation is visible
        out["per_client"] = [{"name": clients_np[ci]["name"], **res} for ci, res in enumerate(results)]
        return out

    def quantized_copy(model):
        """Copy with the head's weights rounded to int8 (symmetric, per tensor) and back.
        Simulates sending an 8-bit head; the backbone stays fp32."""
        q = deepcopy(model)
        with torch.no_grad():
            for prm in q.head.parameters():
                scale = prm.abs().max() / 127.0
                if scale > 0:
                    prm.copy_(torch.round(prm / scale).clamp(-127, 127) * scale)
        return q

    crit = nn.HuberLoss()

    def train_local(ci, start_sd):
        """Local training on client ci from start_sd.
        Returns (state dict, train examples, local optimizer steps)."""
        train_loader = partitions[ci][0]
        model = new_model()
        set_state(model, start_sd)
        adj_mask, adj_norm = adjacencies[ci]

        def loss_fn(m, xb, yb):
            return crit(m(xb.to(device), adj_mask, adj_norm), yb.to(device))

        steps = local_train(model, train_loader, loss_fn, epochs=args.local_epochs,
                            max_batches=args.max_batches,
                            prox_mu=args.prox_mu if args.agg == "fedprox" else None)
        return get_state(model), len(train_loader.dataset), steps

    global_sd = get_state(global_model)
    history = []
    async_info = None
    t_start = time.time()
    val_loaders = [v for _t, v in partitions]

    def log_round(rnd, extra):
        r = score(global_model, val_loaders)
        mins = (time.time() - t_start) / 60
        print(f"round {rnd:2d} | MAE {r['mae']:7.3f} | RMSE {r['rmse']:7.3f} | "
              f"MAPE {r['mape']:6.2f}% | R2 {r['r2']:+.3f} | {mins:.1f} min", flush=True)
        r["round"] = rnd
        r["minutes"] = round(mins, 2)
        r.update(extra)
        history.append(r)

    if args.mode != SYNC:
        global_sd, async_info = run_async_training(
            args, Z if args.agg == "traffic" else None, global_sd, train_local,
            len(partitions), set_state, global_model, log_round, device)

    keys = list(global_sd)

    def sd_to_numpy(sd):
        return [sd[k].detach().cpu().double().numpy() for k in keys]

    def numpy_to_sd(arrs):
        return {k: torch.from_numpy(np.asarray(a)).to(device=device, dtype=global_sd[k].dtype)
                for k, a in zip(keys, arrs)}

    yogi = None
    if args.agg == "fedyogi":
        yogi = FedYogiServer(args.server_lr, args.beta1, args.beta2, args.tau)

    sync_rounds = args.rounds if args.mode == SYNC else 0
    for rnd in range(1, sync_rounds + 1):
        local_states, sizes, steps = [], [], []

        for ci in range(len(partitions)):
            state, n, st = train_local(ci, deepcopy(global_sd))
            print(f"  round {rnd} client {ci + 1}/{len(partitions)} done ({st} local steps)",
                  flush=True)
            local_states.append(state)
            sizes.append(n)
            steps.append(st)

        # FedAvg / FedProx: example-weighted average of client weights.
        # Traffic: same weighted average, with weights from the traffic metrics.
        # FedYogi, FedNova: FedAvg weights, different server rule (baselines.py).
        sizes = np.array(sizes, dtype=float)
        extra = {"local_steps": steps}
        if args.agg == "traffic":
            w, parts = aggregation_weights(Z, sizes, args.agg_coef, args.agg_floor,
                                           penalize_instability=args.agg_penalize_instability,
                                           signed=args.agg_signed, temperature=args.agg_temp)
            agg_info.update({"normalized": parts["normalized"].tolist(),
                             "score": parts["score"].tolist(),
                             "traffic_weights": parts["traffic"].tolist(),
                             "fedavg_weights": parts["fedavg"].tolist()})
        else:
            w = sizes / sizes.sum()
        print(f"  round {rnd} agg weights: " + " ".join(f"{x:.3f}" for x in w)
              + " | local steps: " + " ".join(str(x) for x in steps), flush=True)

        if args.agg in ("fedyogi", "fednova"):
            x = sd_to_numpy(global_sd)
            local_np = [sd_to_numpy(ls) for ls in local_states]
            if args.agg == "fedyogi":
                new = yogi.step(x, local_np, w)
            else:
                new, tau_eff = fednova_aggregate(x, local_np, w, steps)
                extra["tau_eff"] = tau_eff
                print(f"  round {rnd} fednova: tau_eff {tau_eff:.2f}", flush=True)
            new_sd = numpy_to_sd(new)
        else:
            new_sd = {}
            for k in global_sd:
                stacked = torch.stack([ls[k].float() for ls in local_states], dim=0)
                shape = [-1] + [1] * (stacked.dim() - 1)
                weights = torch.tensor(w, dtype=torch.float32, device=stacked.device).reshape(shape)
                new_sd[k] = (stacked * weights).sum(0)
                new_sd[k] = new_sd[k].to(global_sd[k].dtype)
        global_sd = new_sd
        set_state(global_model, global_sd)

        # Evaluate the new global model on each client's val split.
        extra["agg_weights"] = [float(x) for x in w]
        log_round(rnd, extra)

    if args.mode == SYNC:
        n_up = args.rounds * len(partitions)
        async_info = {"mode": SYNC, "total_updates": n_up, "aggregations": args.rounds,
                      "mean_staleness": 0.0, "max_staleness": 0}

    # Final scoring: chosen split, full precision and with an int8 head.
    if args.eval_split == "test":
        final_loaders = test_loaders
    else:
        final_loaders = [v for _t, v in partitions]
    final = score(global_model, final_loaders)
    final_int8 = score(quantized_copy(global_model), final_loaders)
    print(f"\nfinal ({args.eval_split}) fp32 | MAE {final['mae']:.3f} | RMSE {final['rmse']:.3f} | "
          f"MAPE {final['mape']:.2f}% | R2 {final['r2']:+.3f}")
    print(f"final ({args.eval_split}) int8 head | MAE {final_int8['mae']:.3f} | RMSE {final_int8['rmse']:.3f} | "
          f"MAPE {final_int8['mape']:.2f}% | R2 {final_int8['r2']:+.3f}")
    for h, s in enumerate(final["steps"]):
        print(f"  {15 * (h + 1):3d} min | MAE {s['mae']:.3f} | RMSE {s['rmse']:.3f} | "
              f"MAPE {s['mape']:.2f}% | R2 {s['r2']:+.3f}")
    for c in final["per_client"]:
        print(f"  {c['name']:14} | MAE {c['mae']:.3f} | RMSE {c['rmse']:.3f} | "
              f"MAPE {c['mape']:.2f}% | R2 {c['r2']:+.3f}")

    memory["end"] = peak_memory_mb()
    print(f"peak RSS: {format_memory(memory['after_load'])} after loading, "
          f"{format_memory(memory['end'])} over the whole run")

    # Communication: every client uploads the whole model each round.
    n_total = global_model.n_params()
    n_head = global_model.head_params()
    n_clients = len(partitions)
    comm = {
        "model_bytes_fp32": n_total * 4,
        "head_bytes_fp32": n_head * 4,
        "head_bytes_int8": n_head,
        "upload_bytes_per_round_fp32": n_total * 4 * n_clients,
        "upload_bytes_per_round_int8_head": ((n_total - n_head) * 4 + n_head) * n_clients,
    }
    print(f"comm | model {comm['model_bytes_fp32'] / 1024:.1f} KB fp32 per client | head "
          f"{comm['head_bytes_fp32'] / 1024:.1f} KB fp32, {comm['head_bytes_int8'] / 1024:.1f} KB int8")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "clients": [c["name"] for c in clients_np],
                       "head_params": n_head, "total_params": n_total,
                       "model_fix": {"gat_self_loops": bool(getattr(getattr(global_model, "gat", None),
                                                                    "self_loops", False)),
                                     "input_skip": getattr(global_model, "skip", None) is not None},
                       "comm": comm, "agg": agg_info, "async": async_info, "rounds": history,
                       "memory": memory,
                       "final": {"split": args.eval_split, "fp32": final, "int8_head": final_int8}},
                      f, indent=2)
        print(f"saved results to {args.out}")

    print("\nDone. This is the harness that will check parity on the real data:")
    print("target to reproduce from Phase 1 -> MAE 3.70, R2 0.98")

if __name__ == "__main__":
    main()
