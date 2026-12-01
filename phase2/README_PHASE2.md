# Phase 2

Federated traffic forecasting, continuing from Phase 1 (FedAvg + STGNN on PeMS).
This folder adds the Flower port, the Taylor KAN head, the data pipeline, and an
async aggregation experiment.

## Run

```bash
pip install numpy
python verify_data_pipeline.py     # checks the data pipeline on synthetic data
python demo_taylor_kan.py          # parameter counts: B-spline KAN vs Taylor KAN

pip install torch
python run_federated_local.py --head fc       # FedAvg across districts
python run_federated_local.py --head taylor    # same, Taylor KAN head
python run_federated_local.py --head taylor --agg traffic   # traffic-aware aggregation
python run_federated_local.py --head taylor --mode buffered  # async, aggregate every 2 updates
python run_federated_local.py --head taylor --mode staleness --agg traffic   # async + discount

python -m unittest discover -s tests -v        # aggregation tests (numpy only)
```

Async flags (`--mode buffered` or `staleness`, see "Async aggregation" below):
`--buffer-size` (default 2), `--staleness-alpha` (default 0.5, staleness mode only),
`--delay-spread` and `--delay-jitter` (simulated client speeds, default 0.5 and 0.2,
seeded by `--seed`). `--mode sync` (default) is the original round-based loop.

Traffic-aware flags: `--agg-coef a,b,g,d,e,h` sets (α, β, γ, δ, ε, η) of Eq. 14
below (default all 1.0), and `--agg-floor` sets the FedAvg share (default 0.1).
`--agg-penalize-instability` scores σ and Ψ as (1 − normalised value) (see below).
The per-client weights for every round are saved under `rounds[i].agg_weights` in
the `--out` JSON. The raw and normalised metrics and the weights before the floor
are saved under `agg`. Every score (each round's val score and the final score)
also has `per_client`: MAE, RMSE, MAPE and R2 for each district.

## Layout

```
src/
  models/
    kan_params.py     param-count helpers (no torch)
    taylor_kan.py     Taylor KAN layer
    stgnn.py          GAT -> GCN -> GRU -> LayerNorm -> head
  federated/
    client_app.py     Flower client
    server_app.py     Flower server (FedAvg or buffered async)
    strategy_buffered_async.py   buffered/staleness aggregation, async event loop
    sim_intermittency.py         dropout experiment, simulated client delays
    traffic_aggregation.py       traffic-aware aggregation weights
  data/
    windowing.py      windows, split, scaler
    district_data.py  load per-district NPZ, build loaders
tests/test_traffic_aggregation.py
tests/test_async_aggregation.py
scripts/make_synthetic_districts.py
demo_taylor_kan.py
run_federated_local.py
verify_data_pipeline.py
```

## Notes

- The model uses dense adjacency instead of torch-geometric, so it runs without
  the PyG build and can be quantized for edge devices later.
- Taylor KAN order 2 uses ~4 params per edge vs ~12 for the B-spline KAN, so the
  head drops from 495K to 166K params. Whether that helps accuracy under FedAvg
  is the thing to test once real data is in.
- Flower has no built-in async, so the buffered/staleness aggregator is a custom
  strategy.
- The parity check: Flower + FedAvg should reproduce the Phase 1 numbers
  (MAE 3.70, R2 0.98) before trusting the port.

## Aggregation methods

Notation: $K$ clients (districts), client $k$ has $n_k$ training windows, and
$w_k^{r+1}$ is its model after local training in round $r$. Both methods
average the full model, backbone and head.

### FedAvg (`--agg fedavg`, default)

$$
w^{r+1} = \sum_{k=1}^{K} p_k \, w_k^{r+1}, \qquad p_k = \frac{n_k}{\sum_{u=1}^{K} n_u}
$$

### Traffic-aware aggregation (`--agg traffic`)

From Kaur, Sehra et al., "A traffic-aware federated learning prediction framework
with custom aggregation", *Machine Learning with Applications* 23 (2026) 100829,
Sec. 3.5, Eqs. 6-15 and Algorithm 1. Code: `src/federated/traffic_aggregation.py`.

**Client metrics (Eq. 6).** Each client sends a metric vector with its update:

$$
\mathbf{z}_k = \{V_k,\ \mu_k,\ \sigma_k,\ R_k,\ \Phi_k,\ \Psi_k\}
$$

All six come from the client's **training split only**. Flow $c_{k,i}$ is first
converted back to vehicle counts with that district's scaler, since the districts
are z-scored separately. Here $i$ runs over every (time step, sensor) value in the
training span, and $T_k$ is the number of training time steps.

| Metric | Paper | Here |
|---|---|---|
| $V_k$ (Eq. 7) | number of records, $\lvert D_k \rvert$ | number of training windows, $n_k$ |
| $\mu_k$ (Eq. 8) | mean flow | $\mu_k = \frac{1}{M_k}\sum_i c_{k,i}$, over the $M_k$ flow values |
| $\sigma_k$ (Eq. 9) | std of flow | $\sigma_k = \sqrt{\frac{1}{M_k}\sum_i (c_{k,i}-\mu_k)^2}$ |
| $R_k$ (Eq. 10) | $t_{now} - t^{k}_{max}$ | same, in time steps, with $t_{now} = \max_u t^{u}_{max}$ |
| $\Phi_k$ (Eq. 11) | mean speed $\frac{1}{V_k}\sum_i s_{k,i}$ | **substituted:** mean absolute step-to-step change in flow |
| $\Psi_k$ (Eq. 12) | std of speed | **substituted:** std of the step-to-step change in flow |

**Substitutions.** LargeST gives flow only, with no speed column, so $\Phi_k$ and
$\Psi_k$ use flow-change stand-ins. For sensor $j$ at training step $t$, let
$\Delta_{k,t,j} = c_{k,t+1,j} - c_{k,t,j}$. Then

$$
\Phi_k = \frac{1}{(T_k-1)N_k}\sum_{t,j} \lvert \Delta_{k,t,j} \rvert, \qquad
\Psi_k = \sqrt{\frac{1}{(T_k-1)N_k}\sum_{t,j} \left(\Delta_{k,t,j} - \bar\Delta_k\right)^2}
$$

where $\bar\Delta_k$ is the mean of $\Delta_{k,t,j}$. Like speed, these describe
how smoothly traffic moves, but they come from flow, so they are correlated with
$\sigma_k$. Every district covers the same period, so $R_k = 0$ for all $k$. The
term is kept in the code but normalises to 0 and drops out. On the four real
districts $V_k$ is also equal for every client, so it drops out too.

**Normalisation (Eq. 13).** Min-max across clients for each metric $j$, with
$\varepsilon = 10^{-8}$:

$$
\tilde z_{k,j} = \frac{z_{k,j} - \min_u z_{u,j}}{\max_u z_{u,j} - \min_u z_{u,j} + \varepsilon}
$$

The paper inverts $R$ during normalisation so fresher data scores higher. We do
this by normalising $-R_k$, which gives
$\tilde R_k = (\max_u R_u - R_k)/(\max_u R_u - \min_u R_u + \varepsilon)$.

**Score (Eq. 14).** Note the order: $\beta$ goes with $\sigma$ and $\gamma$ with
$\mu$, and `--agg-coef` follows the same order.

$$
\omega_k = \alpha\,\tilde V_k + \beta\,\tilde\sigma_k + \gamma\,\tilde\mu_k
         + \delta\,\tilde R_k + \epsilon\,\tilde\Phi_k + \eta\,\tilde\Psi_k
$$

The coefficients are non-negative. The paper samples them from $[0.1, 1.5]$ and
grid-searches. The week 2 notebook does 8 random draws scored on the validation
split. All coefficients are positive, so a higher $\sigma$ or $\Psi$ raises a
client's weight.

**Penalize-instability variant (`--agg-penalize-instability`, our addition).**
The paper's text says $\beta$ and $\eta$ "penalize instability", but Eq. 14 with
positive coefficients rewards it. This flag follows the text: $\sigma$ and $\Psi$
enter the score as one minus their normalised value, so the most variable client
contributes 0 on those terms and the most stable contributes 1:

$$
\omega_k^{\text{pen}} = \alpha\,\tilde V_k + \beta\,(1 - \tilde\sigma_k) + \gamma\,\tilde\mu_k
         + \delta\,\tilde R_k + \epsilon\,\tilde\Phi_k + \eta\,(1 - \tilde\Psi_k)
$$

with the same Eq. 13 normalisation. Everything else is unchanged: normalise to sum 1, apply the floor, then Eq. 15. If $\sigma$ (or
$\Psi$) is the same for every client, its normalised value is 0 for all, so the
term adds the same constant $\beta$ (or $\eta$) to every client.

**Normalised weights (Algorithm 1, step 11).**

$$
\bar\omega_k = \frac{\omega_k}{\sum_{u=1}^{K} \omega_u}
$$

If every $\omega_k = 0$ (all clients identical, so every $\tilde z = 0$), we use
$\bar\omega_k = 1/K$. The paper does not cover this case.

**Floor (our addition).** Min-max sets the lowest client to 0 on every metric, so
a client that is lowest on all of them gets $\bar\omega_k = 0$ and is dropped.
To prevent that, we mix in the FedAvg weights:

$$
\hat\omega_k = (1 - f)\,\bar\omega_k + f\,p_k, \qquad f = \texttt{--agg-floor} \in [0, 1]
$$

With $f > 0$, every client keeps at least $f\,p_k$. $f = 1$ is exactly FedAvg
and $f = 0$ is the paper's rule. The default is $f = 0.1$.

**Global update (Eq. 15).**

$$
w^{r+1} = \sum_{k=1}^{K} \hat\omega_k \, w_k^{r+1}
$$

The paper recomputes the metrics every round. Our training splits don't change,
so the metrics and weights are the same in every round. They are still logged
each round.

## Async aggregation (`--mode buffered`, `--mode staleness`)

Code: `run_async` and `BufferedAsyncAggregator` in
`src/federated/strategy_buffered_async.py`, `ClientDelays` in
`src/federated/sim_intermittency.py`, wired up in `run_async_training` in
`run_federated_local.py`. Tests: `tests/test_async_aggregation.py`.

**Versions and staleness.** The server holds a global model $g^v$ and a version
counter $v$, which goes up by 1 at every aggregation. A client that pulls the
global at version $b$ trains on it and sends back $w$, tagged with $b$. If the
server is at version $v$ when that update is applied, its staleness is

$$
s = v - b \ \ge 0 .
$$

Updates in one buffer are applied together, so $v$ does not move while an update
waits in the buffer, and $s$ is the same at arrival and at aggregation.

**Simulated client delays.** Each client $k$ gets a base time
$b_k \sim \mathrm{LogNormal}(0, \texttt{spread})$, rescaled so that
$\frac{1}{K}\sum_k b_k = 1$. Each of its updates then takes
$\tau = b_k \, j$ with $j \sim \mathrm{LogNormal}(0, \texttt{jitter})$ drawn fresh,
in simulated time units (1 unit is roughly one average local update). The draws use
their own generator, seeded with `--seed`, so torch's random state is untouched.
With spread = jitter = 0 every update takes exactly 1 unit.

**Event loop.** At $t = 0$ every client pulls $g^0$ and starts training. A client
that starts at $t$ lands its update at $t + \tau$. Arrivals are processed in time
order, with ties broken by start order. Each arrival goes into the buffer, and when
the buffer holds $M$ = `--buffer-size` updates the server aggregates. Clients that
land at the same time pull the global together, after every arrival at that time is
in, and start again straight away. Fast clients therefore send more updates than
slow ones (`async.updates_per_client` in the JSON).

**Equal budget.** Sync with $R$ rounds and $K$ clients trains $U = RK$ local
updates. Async trains exactly $U$ updates too, with the same local epochs and batch
caps per update, so both use the same total amount of client compute. Any updates
still buffered at the end are aggregated in one last, smaller aggregation. With
$M = 2$ and $K = 4$, async makes $U/2 = 2R$ aggregations against $R$ for sync.

**Aggregation.** For a buffer $\mathcal{B}$ of updates $i$, each with client
$k_i$, model $w_i$, base version $b_i$, staleness $s_i$ and $n_i$ training
windows:

1. Rebase every stale update onto the current global, so the server applies the
   client's change rather than overwriting the global with an old model:

$$
\tilde w_i = w_i + \left(g^{v} - g^{b_i}\right)
$$

   For $s_i = 0$ the bracket is exactly 0 and $\tilde w_i = w_i$.

2. Base weight $\pi_i$: $n_i$ for `--agg fedavg`, or the traffic-aware weight
   $\hat\omega_i$ (next paragraph) for `--agg traffic`.

3. Staleness discount:

$$
d(s) = \begin{cases} 1 & \text{buffered} \\ (1 + s)^{-\alpha} & \text{staleness}, \ \alpha = \texttt{--staleness-alpha} \end{cases}
$$

   $d(0) = 1$, and for $\alpha > 0$, $d$ strictly decreases in $s$.

4. Normalise and average:

$$
\hat p_i = \frac{\pi_i \, d(s_i)}{\sum_{j \in \mathcal{B}} \pi_j \, d(s_j)}, \qquad
g^{v+1} = \sum_{i \in \mathcal{B}} \hat p_i \, \tilde w_i
        = g^{v} + \sum_{i \in \mathcal{B}} \hat p_i \left(w_i - g^{b_i}\right)
$$

The second form is FedBuff's server step with server learning rate 1, applying the
weighted mean of the client deltas $w_i - g^{b_i}$.

**Traffic-aware weights in async.** The same Eqs. 13-14, Algorithm 1 step 11 and
floor as in sync, but computed over the updates in the buffer rather than over
all clients. Row $i$ is client $k_i$'s training-split metrics, with the recency
metric replaced by the update's staleness:

$$
\mathbf{z}_i = \{V_{k_i},\ \mu_{k_i},\ \sigma_{k_i},\ R_i = s_i,\ \Phi_{k_i},\ \Psi_{k_i}\}
$$

$R$ is inverted during normalisation as before, so within a buffer the freshest
update scores $\tilde R = 1$ and the stalest scores 0 (weighted by $\delta$). The
floor mixes in $n_i / \sum_{j \in \mathcal{B}} n_j$. In staleness mode the discount
$d(s)$ is applied on top of $\hat\omega_i$, so staleness counts twice there: once
through $\delta \tilde R_i$ and once through $d$. That keeps mode and weighting as
two independent factors in the comparison. Two caveats:

- Min-max runs over only $M$ updates. With $M = 2$ every metric normalises to 0 for
  one update and 1 for the other, so the weights are much more extreme than over
  four clients. The floor still keeps each update at least $f \, n_i / \sum_j n_j$.
- If every update in the buffer has the same staleness, the recency term is 0 for
  all of them and drops out, just as $R$ does in sync.

**Reduces to sync.** With $M = K$ and equal (or zero) delays, every client
starts each "round" from the same global, all staleness values are 0, $d = 1$ and
$\tilde w_i = w_i$, so $g^{v+1} = \sum_k p_k w_k$: synchronous FedAvg, or the sync
traffic weights. `tests/test_async_aggregation.py` checks this bit for bit
against a separate FedAvg loop. Through `run_federated_local.py` the match is to
about $10^{-6}$, because the sync path sums in float32 on the device and the
async path sums in float64 on the CPU.

**Evaluation.** The val split is scored when the number of applied updates passes
another multiple of $K$ (a "round equivalent"), so `rounds` in the JSON has $R$
entries in both modes. `rounds[i].agg_weights` is each client's mean share of the
weight over the aggregations in that window (0 when it is absent from an
aggregation).

**Logged in the JSON under `async`.** `updates`: one entry per update with client,
arrival time, base version, staleness and the aggregation it went into.
`aggregation_log`: one entry per aggregation with clients, base versions,
staleness, $n_i$, base weights $\pi_i$, discounts $d(s_i)$ and final weights
$\hat p_i$ (traffic runs add the pre-floor traffic weights and the normalised
metrics). Also `aggregations`, `mean_staleness`, `max_staleness`,
`updates_per_client`, `weight_share_per_client` and `client_base_time`. Sync runs
have a short `async` entry with zero staleness and $R$ aggregations.
