"""Baseline aggregators: FedProx, FedYogi and FedNova (see README_PHASE2.md).

  FedProx  Li et al., MLSys 2020. Client side only: the local loss gets a
           proximal term (mu/2) ||w - w_global||^2. The server averages like FedAvg.
  FedYogi  Reddi et al., ICLR 2021, Algorithm 2. The server treats the averaged
           client change Delta as a pseudo-gradient and takes a Yogi step.
  FedNova  Wang et al., NeurIPS 2020. Each client's change is divided by its number
           of local steps before averaging, then scaled by the average step count.

The server-side maths works on lists of numpy arrays (one per model tensor), in
float64, so it can be tested without torch. local_train is the one torch piece:
the local training loop shared by every aggregator in run_federated_local.py.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

NDArrays = List[np.ndarray]

# Reddi et al. 2021, Sec. 5: beta1 = 0.9 and beta2 = 0.99 are fixed for FedYogi;
# tau = 1e-3 is the value of their Fig. 2 ("works almost as well as all other
# values"). The server learning rate is grid-searched per task in the paper, with
# no single default; 1e-2 is the most common best value for FedYogi in their
# Table 8, so it is the default here.
YOGI_SERVER_LR = 1e-2
YOGI_BETA1 = 0.9
YOGI_BETA2 = 0.99
YOGI_TAU = 1e-3


def fedavg_weights(sizes) -> np.ndarray:
    sizes = np.asarray(sizes, dtype=np.float64)
    return sizes / sizes.sum()


def weighted_mean(arrays: Sequence[NDArrays], weights) -> NDArrays:
    """sum_k weights_k * arrays_k, tensor by tensor."""
    weights = np.asarray(weights, dtype=np.float64)
    return [sum(w * np.asarray(a[i], dtype=np.float64) for w, a in zip(weights, arrays))
            for i in range(len(arrays[0]))]


def fedavg_aggregate(local: Sequence[NDArrays], weights) -> NDArrays:
    return weighted_mean(local, weights)


def fednova_aggregate(global_params: NDArrays, local: Sequence[NDArrays], weights, steps):
    """FedNova with plain local SGD (a_k = all ones, so ||a_k||_1 = tau_k).

        d_k     = (x - w_k) / tau_k                 normalised client change
        tau_eff = sum_k p_k tau_k
        x_new   = x - tau_eff * sum_k p_k d_k

    With tau_k equal for every client this is sum_k p_k w_k, i.e. FedAvg.
    Returns (new params, tau_eff).
    """
    p = np.asarray(weights, dtype=np.float64)
    tau = np.asarray(steps, dtype=np.float64)
    if (tau <= 0).any():
        raise ValueError(f"every client needs at least one local step, got {list(steps)}")
    tau_eff = float(p @ tau)
    out = []
    for i, x in enumerate(global_params):
        x = np.asarray(x, dtype=np.float64)
        d = sum(pk * (x - np.asarray(w[i], dtype=np.float64)) / tk
                for pk, tk, w in zip(p, tau, local))
        out.append(x - tau_eff * d)
    return out, tau_eff


class FedYogiServer:
    """Server state for FedYogi (Reddi et al. 2021, Algorithm 2).

        Delta_t = sum_k p_k (w_k - x_t)
        m_t     = beta1 m_{t-1} + (1 - beta1) Delta_t
        v_t     = v_{t-1} - (1 - beta2) Delta_t^2 sign(v_{t-1} - Delta_t^2)
        x_{t+1} = x_t + eta m_t / (sqrt(v_t) + tau)

    m_{-1} = 0 and v_{-1} = tau^2 (the algorithm asks for v_{-1} >= tau^2).
    The paper averages Delta uniformly over the sampled clients; here p_k are the
    FedAvg weights, which are uniform when every client has the same data size.
    """

    def __init__(self, server_lr=YOGI_SERVER_LR, beta1=YOGI_BETA1, beta2=YOGI_BETA2,
                 tau=YOGI_TAU):
        if server_lr <= 0 or tau <= 0:
            raise ValueError("server_lr and tau must be > 0")
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError("beta1 and beta2 must be in [0, 1)")
        self.server_lr = server_lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.tau = tau
        self.m = None
        self.v = None
        self.t = 0

    def step(self, global_params: NDArrays, local: Sequence[NDArrays], weights) -> NDArrays:
        x = [np.asarray(a, dtype=np.float64) for a in global_params]
        avg = weighted_mean(local, weights)
        delta = [a - xi for a, xi in zip(avg, x)]
        if self.m is None:
            self.m = [np.zeros_like(xi) for xi in x]
            self.v = [np.full_like(xi, self.tau ** 2) for xi in x]
        new = []
        for i, (xi, d) in enumerate(zip(x, delta)):
            d2 = d * d
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * d
            self.v[i] = self.v[i] - (1.0 - self.beta2) * d2 * np.sign(self.v[i] - d2)
            new.append(xi + self.server_lr * self.m[i] / (np.sqrt(self.v[i]) + self.tau))
        self.t += 1
        return new


def local_train(model, loader, loss_fn, epochs=1, max_batches=0, prox_mu=None,
                lr=1e-3, weight_decay=1e-4, clip=1.0):
    """Local training used by every aggregator. Returns the number of optimizer steps.

    loss_fn(model, xb, yb) -> scalar loss (moves the batch to the device itself).
    prox_mu None: plain local loss (FedAvg, FedYogi, FedNova, traffic).
    prox_mu = mu: FedProx, loss + (mu/2) ||w - w_start||^2 over every trainable
    parameter, where w_start is the model as it was when local training began
    (the global model the client pulled). The term is added even for mu = 0, so
    the mu = 0 test exercises the real code path.
    """
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    anchor = None
    if prox_mu is not None:
        if prox_mu < 0:
            raise ValueError("prox_mu must be >= 0")
        anchor = [p.detach().clone() for p in params]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    steps = 0
    for _ in range(epochs):
        for bi, (xb, yb) in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            opt.zero_grad()
            loss = loss_fn(model, xb, yb)
            if anchor is not None:
                prox = sum(((p - a) ** 2).sum() for p, a in zip(params, anchor))
                loss = loss + 0.5 * prox_mu * prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            steps += 1
    return steps
