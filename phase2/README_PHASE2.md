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
python run_federated_local.py --head taylor --agg fedprox --prox-mu 0.01       # baselines
python run_federated_local.py --head taylor --agg fedyogi
python run_federated_local.py --head taylor --agg fednova
python run_federated_local.py --head taylor --agg traffic --agg-signed --agg-coef=-0.5,1,0.2,0,-1,0.3

# all 9 LargeST districts (two data folders), neighbour-list GAT, capped rounds
python run_federated_local.py --data data_real,data_hold --resample 3 --gat neighbors     --head taylor --taylor-order 1 --max-train-batches 200

python -m unittest discover -s tests -v        # aggregation tests (FedProx and GAT tests need torch)
```

Baseline flags: `--agg fedprox` with `--prox-mu` (default 0.01); `--agg fedyogi` with
`--server-lr` (default 1e-2), `--beta1` (0.9), `--beta2` (0.99), `--tau` (1e-3);
`--agg fednova` (no flags). FedYogi and FedNova are synchronous server rules and
need `--mode sync`. FedProx also works with the async modes (its proximal term
anchors on the global the client pulled). See "Baselines" below.

Signed traffic flags: `--agg-signed` lets the `--agg-coef` values be negative and
maps scores to weights with a softmax (temperature `--agg-temp`, default 1.0);
`--agg-floor` still applies. Write negative coefficients as `--agg-coef=-0.5,...`
with `=`, otherwise argparse takes the leading `-` for a new flag.

Data flags: `--data` takes one folder or several comma-separated ones; every
`district_*` folder in them becomes a client, sorted by name (a district found in
two folders is an error). `--max-train-batches` (same as `--max-batches`) caps the
train batches per client per local epoch, so a round stays bounded. `--gat
neighbors` runs the same graph attention over a neighbour list instead of a dense
N x N matrix; it is needed for the big districts (see "9 districts" below). The
default `--gat dense` keeps earlier results reproducible.

Async flags (`--mode buffered` or `staleness`, see "Async aggregation" below):
`--buffer-size` (default 2), `--staleness-alpha` (default 0.5, staleness mode only),
`--delay-spread` and `--delay-jitter` (simulated client speeds, default 0.5 and 0.2,
seeded by `--seed`), `--async-server-lr` (server learning rate, default
buffer size / (2 x clients); see "Async aggregation"). `--mode sync` (default) is the original round-based loop.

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
    stgnn.py          GAT -> GCN (+ input skip) -> GRU -> LayerNorm -> head
  federated/
    client_app.py     Flower client
    server_app.py     Flower server (FedAvg or buffered async)
    strategy_buffered_async.py   buffered/staleness aggregation, async event loop
    sim_intermittency.py         dropout experiment, simulated client delays
    traffic_aggregation.py       traffic-aware aggregation weights (also signed)
    baselines.py                 FedProx, FedYogi, FedNova, shared local training loop
  data/
    windowing.py      windows, split, scaler
    district_data.py  load per-district NPZ (streamed), build loaders
tests/test_traffic_aggregation.py
tests/test_async_aggregation.py
tests/test_baselines.py
scripts/make_synthetic_districts.py
ccdb/             Alliance (nibi) setup, sbatch jobs, summarize.py, README
colab_week3_aggregators.ipynb   week 3: baselines vs traffic-aware vs signed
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

## v9 fixes

**STGNN lost each sensor's own reading.** The adjacency built from sensor
coordinates has no self-loops, and the v8 GAT masked attention to the adjacency,
so a sensor's GAT output was a mix of its neighbours' features only. The GCN then
averaged again, and there was no other path from the input to the GRU, so the
sensor's own level only came back diluted and mixed with its 2-hop
neighbourhood. On 9 districts the v8 STGNN scored test MAE 50.9 against 19.0 for
the GRU-only model, flat across forecast steps (49 to 53 vs 13 to 25), with every
head the same. The fix in `src/models/stgnn.py`: the GAT attends to the sensor
itself (`self_loops=True`, for both the dense and the neighbour-list form), and
a linear projection of the sensor's own inputs is added to the graph features
before the GRU (`input_skip=True`). The head still gets the same
(B x N, `gru_hidden`) input, so the FC, Taylor and B-spline heads plug in
unchanged; the model gains 6 x 32 + 32 = 224 parameters. Self-loops alone are
not enough: with them the GAT and GCN still average the sensor with its
neighbours through the same weights, and the own-signal test below still fails;
the input skip is what fixes it. `STGNN(..., gat_self_loops=False,
input_skip=False)` is the v8 model.

Tests: `TestSTGNNKeepsOwnSignal` (`tests/test_models.py`), a task where each
sensor's target is its own level and the neighbours carry no information about
it. After 150 steps the GRU-only model reaches MSE 0.004 (target variance 2.25),
the fixed STGNN matches it, and the v8 STGNN stays at 1.52.
`test_gat_self_loops_dense_and_neighbor_list_agree` (`tests/test_baselines.py`)
checks the two GAT forms still agree when the mask already has some self-loops.

Central diagnostic on district 5 (`scripts/diagnose_stgnn.py`, CPU, batch 16,
60 batches per epoch, val split, 800 windows): the GRU-only model reached val
MAE 10.30 (R2 0.959) after 4 epochs; the v8 STGNN was at 36.72 (R2 0.599) after 3,
with its predictions correlating more with the neighbours' mean target (0.944)
than with the sensor's own (0.937). The run was stopped there (the machine ran
low on memory), so the rest of the ablation table is still to be run.

**Async diverged on 9 districts.** Undamped server step; fixed with a server
learning rate. See "Async aggregation" below.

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

**Signed variant (`--agg-signed`, our addition, agreed with the supervisor).**
In Eq. 14 every coefficient is non-negative, so a metric can only raise a
client's weight. Penalize-instability flips two metrics by hand. The signed
variant drops the sign constraint instead and lets the data (the validation
search) decide the direction of every metric:

$$
\omega_k = \alpha\,\tilde V_k + \beta\,\tilde\sigma_k + \gamma\,\tilde\mu_k
         + \delta\,\tilde R_k + \epsilon\,\tilde\Phi_k + \eta\,\tilde\Psi_k,
\qquad \alpha, \beta, \gamma, \delta, \epsilon, \eta \in \mathbb{R}
$$

with the same Eq. 13 normalisation, so $\tilde z_{k,j} \in [0, 1]$. A negative
coefficient means a higher value of that metric *lowers* the weight. Since
$\omega_k$ can now be negative (or sum to 0), dividing by $\sum_u \omega_u$ no
longer gives weights. Instead the scores go through a softmax over clients with
temperature $T$ = `--agg-temp` (default 1), tilted by the FedAvg weights
$p_k = n_k / \sum_u n_u$:

$$
\bar\omega_k = \frac{p_k \exp(\omega_k / T)}{\sum_{u=1}^{K} p_u \exp(\omega_u / T)}
            = \operatorname{softmax}_k\!\left(\frac{\omega_k}{T} + \log p_k\right)
$$

The floor and Eq. 15 then apply unchanged: $\hat\omega_k = (1 - f)\,\bar\omega_k + f\,p_k$.

Properties (all checked in `tests/test_traffic_aggregation.py`, class
`TestSignedAggregation`):

- All coefficients 0 gives $\omega_k = 0$, so $\bar\omega_k = p_k$ and
  $\hat\omega_k = p_k$: exactly FedAvg. That is why the softmax is tilted by
  $p_k$. With equal client sizes (our districts all have the same number of
  windows) $\log p_k$ is a constant and this is a plain softmax of $\omega_k / T$.
- The log weights are linear in the coefficients:
  $\log \bar\omega_a - \log \bar\omega_b = (\omega_a - \omega_b)/T + \log(p_a/p_b)$.
  Flipping the sign of one coefficient therefore exactly reverses that metric's
  contribution to every pairwise log ratio, and with only that coefficient
  non-zero (and equal sizes) it reverses the ranking of the clients.
- $\bar\omega_k > 0$ and $\sum_k \bar\omega_k = 1$, so $\sum_k \hat\omega_k = 1$
  and $\hat\omega_k \ge f\,p_k$. Unlike the unsigned rule, no client can reach
  weight 0 even without the floor, but the floor still bounds how small it gets
  when coefficients are large or $T$ is small.
- $T$ sets how sharp the weights are: $T \to \infty$ gives FedAvg, small $T$
  puts almost all the non-floor weight on the top-scoring client. Since
  $\tilde z \in [0, 1]$, the ratio between two clients' $\bar\omega$ is at most
  $\exp(\sum_j |c_j| / T)$ times their FedAvg ratio.
- The softmax is computed as $\exp(x - \max x)$, so it is stable for any
  coefficient size.

Async (`--mode buffered` / `staleness`) uses the same rule over the updates in
the buffer, exactly like the unsigned weights (see "Async aggregation").
`--agg-penalize-instability` can be combined with `--agg-signed`, but it is
redundant: flipping $\tilde\sigma$ to $1 - \tilde\sigma$ only changes the sign
of $\beta$'s effect and adds a constant, which the softmax ignores.

The week 3 notebook picks the signed coefficients by a random search on the
validation split: 6 sets drawn uniformly from $[-1.5, 1.5]^6$, 3 rounds, best
val MAE.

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

## Baselines (`--agg fedprox`, `fedyogi`, `fednova`)

The standard baselines that Kaur, Sehra et al. compare against. Code:
`src/federated/baselines.py`, tests: `tests/test_baselines.py`. Notation as
above: global model $x^r$ at the start of round $r$, client $k$ trains it for
$\tau_k$ local optimizer steps (AdamW, lr $10^{-3}$, as for FedAvg) and returns
$w_k^{r+1}$; $p_k = n_k / \sum_u n_u$. Every client's step count is printed each
round and saved as `rounds[i].local_steps`.

### FedProx (`--agg fedprox`)

Li et al., "Federated Optimization in Heterogeneous Networks", MLSys 2020. The
client minimises its loss plus a proximal term that keeps it near the global
model it started from:

$$
\min_w \; h_k(w; x^r) = F_k(w) + \frac{\mu}{2}\,\lVert w - x^r \rVert^2,
\qquad \mu = \texttt{--prox-mu} \ (\text{default } 0.01)
$$

$F_k$ is the usual Huber loss on the client's batches, and the norm runs over
every trainable parameter. The gradient of the extra term is
$\mu (w - x^r)$. The server then aggregates exactly like FedAvg,
$x^{r+1} = \sum_k p_k w_k^{r+1}$. With $\mu = 0$ it is FedAvg; the test checks
this bit for bit against the FedAvg local loop (the term is still computed, it
is just multiplied by 0).

### FedYogi (`--agg fedyogi`)

Reddi et al., "Adaptive Federated Optimization", ICLR 2021, Algorithm 2. The
server treats the averaged client change as a pseudo-gradient and applies the
Yogi optimizer to it, coordinate by coordinate:

$$
\Delta^r = \sum_k p_k \left(w_k^{r+1} - x^r\right)
$$

$$
m^r = \beta_1 m^{r-1} + (1 - \beta_1)\,\Delta^r, \qquad
v^r = v^{r-1} - (1 - \beta_2)\,(\Delta^r)^2 \operatorname{sign}\!\left(v^{r-1} - (\Delta^r)^2\right)
$$

$$
x^{r+1} = x^r + \eta\,\frac{m^r}{\sqrt{v^r} + \tau}
$$

with $m^{-1} = 0$ and $v^{-1} = \tau^2$ (Algorithm 2 asks for
$v^{-1} \ge \tau^2$). Unlike Adam, $v$ moves *additively* towards $\Delta^2$, so
it can't collapse quickly after a few small updates. Defaults: $\beta_1 = 0.9$
and $\beta_2 = 0.99$ are fixed in the paper (Sec. 5). $\tau = 10^{-3}$ is the
value of their Fig. 2, which they say works almost as well as all the others.
The paper grid-searches $\eta$ per task and gives no single default; $10^{-2}$
is the most common best value for FedYogi in their Table 8, so `--server-lr`
defaults to it. The paper averages $\Delta$ uniformly over the sampled clients;
we use $p_k$, which is the same when the clients are equal in size (ours are).
The test checks one step on a toy example against hand-computed numbers.

Because $m/(\sqrt v + \tau)$ is roughly $\pm 1$ for coordinates with a steady
sign, each parameter moves by about $\eta$ per round. With $\eta = 10^{-2}$ and
only 5 rounds, FedYogi can therefore move much less than FedAvg, which applies
the full client change. That is part of the method as specified, not a bug; a
fair comparison over few rounds would tune $\eta$ on the validation split.

### FedNova (`--agg fednova`)

Wang et al., "Tackling the Objective Inconsistency Problem in Heterogeneous
Federated Optimization", NeurIPS 2020. Clients that take more local steps move
further, and FedAvg then biases the global model towards their objectives.
FedNova divides each client's change by its step count before averaging:

$$
d_k = \frac{x^r - w_k^{r+1}}{\tau_k}, \qquad
\tau_{\text{eff}} = \sum_k p_k \tau_k, \qquad
x^{r+1} = x^r - \tau_{\text{eff}} \sum_k p_k\, d_k
$$

This is the plain-SGD form, where the normalising vector $a_k$ is all ones and
$\lVert a_k \rVert_1 = \tau_k$. Our clients use AdamW, which has no exact
$a_k$, so this is the standard approximation.

**With equal local steps it reduces to FedAvg:** if $\tau_k = \tau$ for every
$k$, then $\tau_{\text{eff}} = \tau$ and
$x^{r+1} = x^r - \sum_k p_k (x^r - w_k^{r+1}) = \sum_k p_k w_k^{r+1}$. Every
LargeST district covers the same period, so every client has the same number of
training windows and therefore the same $\tau_k$ (also when
`--max-train-batches` caps it). FedNova should match FedAvg up to float rounding
on our data, and the logged `local_steps` show why. It only differs when step
counts differ, for example with unequal data or a different batch size per
client. The test checks the equal-steps case against FedAvg, and an
unequal-steps case against the formula.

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
\bar w = \sum_{i \in \mathcal{B}} \hat p_i \, \tilde w_i
        = g^{v} + \sum_{i \in \mathcal{B}} \hat p_i \left(w_i - g^{b_i}\right)
$$

5. Server step with learning rate $\eta$ = `--async-server-lr`, i.e. $g^{v+1} = g^v + \eta\,(\bar w - g^v)$:

$$
g^{v+1} = g^{v} + \eta \sum_{i \in \mathcal{B}} \hat p_i \left(w_i - g^{b_i}\right)
$$

This is FedBuff's server step, applying the weighted mean of the client deltas
$w_i - g^{b_i}$, damped by $\eta$. The default is $\eta = M / (2K)$ (0.25 for 4
districts, 0.111 for 9, both with $M = 2$), capped at 1.

**Why the server learning rate (v9 fix).** Up to v8 the runner used $\eta = 1$.
On 9 districts with $M = 2$ (staleness mean 3.56, max 9) buffered and staleness
runs diverged: test MAE 700 to 900 against about 50 for sync. In a sync round the
global moves once, by the mean of all $K$ deltas. With $M < K$ it moves $K/M$
times per round equivalent, and each delta was computed from a global $s$
versions old. A full local epoch takes a client most of the way to its own
optimum, so a delta is roughly (client optimum $- g^{b_i}$). Added on top of a
global that has already moved toward it, it overshoots, and with $\eta = 1$ the
overshoots compound. The staleness discount does not help, because it is
renormalised within the buffer (step 4): a buffer of two equally stale updates
gets weights 1/2, 1/2, the same as two fresh ones. $\eta = M/K$ makes the total
movement per round equivalent match sync, but still rings at 5 rounds when local
training nearly converges (up to 2.5x the sync loss in the 9-client simulation);
$\eta = M/(2K)$ stays within 1.5x. `TestNineClientStability` in
`tests/test_async_aggregation.py` checks the default stays within 2x of sync over
5 delay seeds and that $\eta = 1$ diverges. With a full buffer ($M = K$) and zero
delays, pass `--async-server-lr 1` to reproduce sync exactly (the aggregator's
own default is still 1, which the sync-equivalence tests use).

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

## 9 districts (`--data data_real,data_hold`)

`--data` takes several comma-separated folders, so all 9 LargeST districts (3,
4, 5, 6, 7, 8, 10, 11, 12) can be clients:

```bash
python run_federated_local.py --data data_real,data_hold --resample 3 --gat neighbors \
    --head taylor --taylor-order 1 --kan-hidden 64 --agg fedavg
```

Clients are every `district_*` folder found, sorted by name (one folder gives
the same order as before). A district that appears in two folders is an error.

**Host memory.** At 5-min resolution the 9 flow tensors are 21.7 GB as float32
(district 4 alone is 5.9 GB), and the old loader held each one in full plus a
float32 copy. The loader now streams each `.npz`: it decompresses whole
resample blocks a chunk at a time and writes the resampled rows straight into
the output, so the full-resolution tensor never exists in memory. The result is
bit-identical to the old `resample_tensor(np.load(...))` path (checked on
districts 5 and the synthetic data at `--resample` 1 and 3). The lazy windows
then hold one view of each tensor (`np.asarray` instead of `astype`, so no
copy). With `--resample 3` the 9 tensors take 6.9 GB.

Measured on all 9 districts (Windows laptop, 16 GB, CPU, `--resample 3
--gat neighbors --agg traffic --agg-signed`, 1 round of 2 batches of 8). The
runner prints these and saves them under `memory` in the `--out` JSON:

| point | peak working set (RSS) | peak committed |
|---|---|---|
| after loading the 9 districts | 6,845 MB | 8,609 MB |
| after the traffic-aware client metrics | 6,912 MB | 8,755 MB |
| whole run (incl. training on CPU) | 6,912 MB | 9,592 MB |

All are under 12 GB. Committed memory is the conservative number: it also
counts memory that was reserved but never touched, and chunk buffers that are
freed straight after use. On Linux (Colab, the cluster) the runner reports
`ru_maxrss`, which corresponds to the first column. On a GPU the activations
live in GPU memory, so host memory stays near the after-loading figure.

**GPU memory (`--gat neighbors`).** The dense GAT builds attention tensors of
shape (batch x lookback, N, N): about 17 GB each for district 4 (N = 2352) at
batch 64, with several kept for backward, which does not fit even an 80 GB GPU.
`--gat neighbors` computes the same masked softmax over each node's neighbour
list (N x D with D the max degree, 18 for district 4), so the big tensors are
(batch x lookback, N, D, F), about 4 GB there. Forward and gradients match the
dense layer to float rounding (`TestNeighborGAT`). Dropout on the attention
draws a different random mask, so runs aren't bit-identical to `--gat dense`
for the same seed. Dense stays the default, so the 4-district week 1 and 2
results reproduce exactly.

**Bounding a round.** One local epoch at 15-min resolution is 24,512 windows,
about 383 batches of 64 per district. `--max-train-batches` (same as
`--max-batches`) caps the batches per client per local epoch.
`ccdb/README.md` shows how to time one round on the cluster before choosing a
cap. Use the same cap for every aggregation in a comparison.

Loading the 9 districts took 7.5 minutes on the laptop the first time and 84 s
once the files were in the OS cache. The time is mostly zlib decompression of
the `.npz` files.
