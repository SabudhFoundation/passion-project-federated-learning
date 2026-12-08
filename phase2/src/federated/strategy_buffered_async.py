"""Buffered asynchronous aggregation with optional staleness weighting."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

NDArrays = List[np.ndarray]

SYNC = "sync"
BUFFERED = "buffered"
STALENESS = "staleness"

def async_server_lr(lr, buffer_size: int, n_clients: int) -> float:
    """Server learning rate for async training: `lr` if given, else the default
    buffer_size / (2 * n_clients), capped at 1.

    Why it is needed: every aggregation adds the mean of the buffered deltas
    w_k - g_base to the global. In a sync round the global moves once, by the mean
    of all n deltas. With a buffer of K < n it moves n / K times per round
    equivalent, and each delta was computed from a global that is s versions old
    (s ~ n / K - 1 on average). A full local epoch takes a client most of the way to
    its own optimum, so a delta is roughly (target - g_base); added on top of a
    global that has already moved toward that target, it overshoots, and with
    eta = 1 the overshoots compound (the v8 9-district async runs: staleness mean
    3.56, max 9, test MAE 700 to 900 vs ~50 sync). eta = K / n makes the total
    movement per round equivalent match sync but still rings at 5 rounds when
    local training nearly converges; half of that stays within 1.5x of the sync
    loss in the 9-client simulation (tests/test_async_aggregation.py).
    """
    if lr is not None:
        return float(lr)
    return min(1.0, buffer_size / (2.0 * n_clients))


@dataclass
class ClientUpdate:
    """One client's contribution, tagged with the global version it started from."""

    client_id: int
    parameters: NDArrays
    num_examples: int
    base_version: int  # global version this client pulled before training

@dataclass
class BufferedAsyncAggregator:
    """Framework-agnostic async aggregation core."""

    mode: str = BUFFERED
    buffer_size: int = 2          # K: aggregate once this many updates have landed
    staleness_alpha: float = 0.5  # discount exponent; 0 disables discounting
    server_lr: float = 1.0        # 1.0 = full step, <1 = damped global step
    # rebase=True: a stale update is moved onto the current global before
    # averaging, w' = w + (g_now - g_base), i.e. the server applies the client's
    # delta w - g_base (FedBuff). rebase=False averages the raw client models, so
    # each aggregation replaces the global and drops the progress of clients that
    # are not in the buffer. Both are identical when every staleness is 0.
    rebase: bool = True
    # Optional base weights: weight_fn(buffer, staleness) -> (weights, extras dict).
    # None means FedAvg (num_examples). The staleness discount is applied on top
    # and the product is normalised to sum to 1.
    weight_fn: Optional[Callable] = None

    version: int = 0
    _buffer: List[ClientUpdate] = field(default_factory=list)
    _global: Optional[NDArrays] = None

    # -- bookkeeping for the report ---------------------------------------
    n_aggregations: int = 0
    n_updates_applied: int = 0
    staleness_log: List[int] = field(default_factory=list)
    aggregation_log: List[dict] = field(default_factory=list)
    _buffer_staleness: List[int] = field(default_factory=list)
    _clock: Optional[float] = None
    _versions: dict = field(default_factory=dict)  # version -> global, for rebasing

    def initialise(self, parameters: NDArrays) -> None:
        self._global = [p.copy() for p in parameters]
        self.version = 0
        self._versions = {0: self._global}

    def forget_before(self, version: int) -> None:
        """Drop stored globals older than `version` (no update can start from them any more)."""
        for v in [v for v in self._versions if v < version]:
            del self._versions[v]

    def get_global(self) -> NDArrays:
        assert self._global is not None, "call initialise() first"
        return [p.copy() for p in self._global]

    def staleness(self, update: ClientUpdate) -> int:
        """s = current global version - version the client started from."""
        return max(0, self.version - update.base_version)

    def _staleness_weight(self, update: ClientUpdate) -> float:
        if self.mode != STALENESS:
            return 1.0
        s = self.staleness(update)
        return float((1.0 + s) ** (-self.staleness_alpha))

    def submit(self, update: ClientUpdate, time: Optional[float] = None) -> bool:
        """Add an update. Returns True if this triggered an aggregation.

        `time` is the simulated arrival time, only used for the log.
        """
        self._buffer.append(update)
        s = self.staleness(update)
        self.staleness_log.append(s)
        self._buffer_staleness.append(s)
        self._clock = time

        threshold = self.buffer_size if self.mode != SYNC else self._sync_threshold
        if len(self._buffer) >= threshold:
            self._aggregate()
            return True
        return False

    _sync_threshold: int = 4  # overwritten by the caller for SYNC mode

    def flush(self) -> bool:
        """Force aggregation of whatever is buffered. Used at end of a run."""
        if not self._buffer:
            return False
        self._aggregate()
        return True

    def _aggregate(self) -> None:
        assert self._global is not None

        # Staleness is fixed at submit time: the version only moves here, after
        # the whole buffer is applied, so it equals the staleness at aggregation.
        stal = list(self._buffer_staleness)
        discount = [self._staleness_weight(u) for u in self._buffer]
        extras: dict = {}
        if self.weight_fn is None:
            base = [float(u.num_examples) for u in self._buffer]
            weights = np.array(
                [u.num_examples * d for u, d in zip(self._buffer, discount)],
                dtype=np.float64,
            )
        else:
            base, extras = self.weight_fn(self._buffer, stal)
            base = [float(b) for b in base]
            weights = np.array(base, dtype=np.float64) * np.array(discount, dtype=np.float64)
        total = weights.sum()
        if total <= 0:
            self._buffer.clear()
            self._buffer_staleness.clear()
            return
        weights = weights / total

        # Rebase stale updates onto the current global: w' = w + (g_now - g_base).
        # Skipped when s = 0, so a fresh update enters unchanged (bit for bit).
        params = []
        for u, s in zip(self._buffer, stal):
            if self.rebase and s > 0:
                g_base = self._versions[u.base_version]
                params.append([p + (g - b) for p, g, b in zip(u.parameters, self._global, g_base)])
            else:
                params.append(u.parameters)

        # Weighted mean of the (rebased) client parameters.
        agg = [
            np.sum([w * p[i] for w, p in zip(weights, params)], axis=0)
            for i in range(len(self._global))
        ]

        # Damped server step: g <- (1-lr) g + lr * agg
        if self.server_lr >= 1.0:
            self._global = agg
        else:
            self._global = [
                (1.0 - self.server_lr) * g + self.server_lr * a
                for g, a in zip(self._global, agg)
            ]

        self.aggregation_log.append({
            "index": self.n_aggregations,
            "time": self._clock,
            "from_version": self.version,
            "clients": [int(u.client_id) for u in self._buffer],
            "base_versions": [int(u.base_version) for u in self._buffer],
            "staleness": [int(x) for x in stal],
            "num_examples": [int(u.num_examples) for u in self._buffer],
            "base_weights": base,
            "discount": discount,
            "weights": [float(w) for w in weights],
            **extras,
        })
        self.n_aggregations += 1
        self.n_updates_applied += len(self._buffer)
        self.version += 1
        self._versions[self.version] = self._global
        self._buffer.clear()
        self._buffer_staleness.clear()

    def summary(self) -> dict:
        sl = self.staleness_log
        return {
            "mode": self.mode,
            "global_version": self.version,
            "aggregations": self.n_aggregations,
            "updates_applied": self.n_updates_applied,
            "mean_staleness": float(np.mean(sl)) if sl else 0.0,
            "max_staleness": int(np.max(sl)) if sl else 0,
        }

def run_async(
    agg: BufferedAsyncAggregator,
    n_clients: int,
    total_updates: int,
    duration: Callable[[int], float],
    train: Callable[[int, NDArrays], Tuple[NDArrays, int]],
    on_aggregate: Optional[Callable[[BufferedAsyncAggregator], None]] = None,
) -> List[dict]:
    """Event-driven simulation of buffered async training.

    Every client pulls the global model at time 0 and starts training. A client
    that starts at time t from global version v lands its update at
    t + duration(client), tagged with base version v. Arrivals are processed in
    time order (ties in start order) and the aggregator applies the buffer once
    it holds `buffer_size` updates. Clients that land at the same time pull the
    global together, after all of that time's arrivals are in, then start again.
    Exactly `total_updates` updates are trained and submitted; whatever is still
    buffered at the end is flushed.

    train(client, global_params) -> (params, num_examples) runs local training.
    It is called when the client starts, on the global it pulled.
    on_aggregate(agg) is called after every aggregation, including the flush.

    With buffer_size = n_clients and equal (or zero) durations this is
    synchronous FedAvg: every round all clients start from the same global and
    the server averages all of them.

    Returns one log dict per update, in arrival order.
    """
    if total_updates < 1:
        raise ValueError("total_updates must be >= 1")
    heap: list = []
    seq = 0
    started = 0
    log: List[dict] = []

    def start(c: int, now: float) -> None:
        nonlocal seq, started
        base = agg.version
        params, n = train(c, agg.get_global())
        heapq.heappush(heap, (now + float(duration(c)), seq, c, base, params, n))
        seq += 1
        started += 1

    for c in range(n_clients):
        if started < total_updates:
            start(c, 0.0)

    while heap:
        now = heap[0][0]
        landed = []
        while heap and heap[0][0] == now:
            t, _, c, base, params, n = heapq.heappop(heap)
            agg_index = agg.n_aggregations       # the aggregation this update goes into
            fired = agg.submit(ClientUpdate(c, params, n, base), time=t)
            log.append({"client": int(c), "time": float(t), "base_version": int(base),
                        "staleness": int(agg.staleness_log[-1]), "aggregation": int(agg_index)})
            landed.append(c)
            if fired and on_aggregate is not None:
                on_aggregate(agg)
        for c in landed:
            if started < total_updates:
                start(c, now)
        # keep only the globals that in-flight or buffered updates started from
        bases = [e[3] for e in heap] + [u.base_version for u in agg._buffer]
        agg.forget_before(min(bases) if bases else agg.version)

    if agg.flush() and on_aggregate is not None:
        on_aggregate(agg)
    return log


# ---------------------------------------------------------------------------
# Flower wrapper.
#
# Imported lazily so this module stays usable (and testable) without flwr
# installed. `pip install flwr[simulation]` to enable.
# ---------------------------------------------------------------------------

def build_flower_strategy(
    mode: str = BUFFERED,
    buffer_size: int = 2,
    staleness_alpha: float = 0.5,
    fraction_fit: float = 1.0,
    min_available_clients: int = 4,
):
    """Return a Flower Strategy backed by BufferedAsyncAggregator.

    Flower samples clients each round and waits for the round to close, so this
    is *semi*-asynchronous: within a round we aggregate as soon as `buffer_size`
    results are in and treat the remainder as stale arrivals folded into the
    next aggregation. True async requires patching Flower's coordination layer
    (see arXiv:2606.24230); semi-async is the tractable version and is what the
    FedBuff line of work actually does in production.
    """
    from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
    from flwr.server.strategy import FedAvg

    class FlowerBufferedAsyncStrategy(FedAvg):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.agg = BufferedAsyncAggregator(
                mode=mode,
                buffer_size=buffer_size,
                staleness_alpha=staleness_alpha,
            )
            self.agg._sync_threshold = min_available_clients
            self._client_versions: dict[str, int] = {}

        def aggregate_fit(self, server_round, results, failures):
            if not results:
                return None, {}

            if self.agg._global is None:
                self.agg.initialise(parameters_to_ndarrays(results[0][1].parameters))

            for client_proxy, fit_res in results:
                cid = str(client_proxy.cid)
                base = self._client_versions.get(cid, self.agg.version)
                self.agg.submit(
                    ClientUpdate(
                        client_id=hash(cid) % 10_000,
                        parameters=parameters_to_ndarrays(fit_res.parameters),
                        num_examples=fit_res.num_examples,
                        base_version=base,
                    )
                )
                self._client_versions[cid] = self.agg.version

            # Anything still buffered at round end is carried, not dropped.
            metrics = self.agg.summary()
            metrics["failures"] = len(failures)
            return ndarrays_to_parameters(self.agg.get_global()), metrics

    return FlowerBufferedAsyncStrategy(
        fraction_fit=fraction_fit,
        min_available_clients=min_available_clients,
        min_fit_clients=min_available_clients,
    )
