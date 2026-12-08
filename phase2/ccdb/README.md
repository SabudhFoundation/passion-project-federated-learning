# Running on the Alliance cluster (nibi)

## v9: re-run on the fixed model (`submit_fix.sh`)

v9 fixes two bugs found in the v8 results (details in `README_PHASE2.md`,
"v9 fixes"): the STGNN lost each sensor's own reading (GAT without self-loops,
no residual path; 9-district MAE 50.9 vs 19.0 for the GRU-only model), and the
async modes diverged on 9 districts (undamped server step; MAE 700 to 900). The
v8 STGNN numbers in `results_week2`, `results_week3` and `results_9d`, and the v8
async numbers, are superseded. Re-run what is needed with:

```bash
cd ~/fedkan/phase2
export CCDB_ACCOUNT=def-sukhjit-ab
bash ccdb/submit_fix.sh              # 4 districts, 31 tasks -> $SCRATCH/fedkan/results_fix
bash ccdb/submit_fix.sh --with-9d    # the same plus the optional 9-district job (7 tasks)
```

| job | GPU | time | tasks | results |
|---|---|---|---|---|
| `fedkan_fix_4d` | `nvidia_h100_80gb_hbm3_2g.20gb:1` | 0:45:00 | heads `taylor_o1_h64`, `taylor_o2_h16`, `fc_h64`, `bspline_h64` with `fedavg` x seeds 0,1,2 (12); `taylor_o1_h64` with `fedprox fednova traffic traffic_penalize traffic_signed` x seeds 0,1,2 (15); async `buffered`/`staleness` x `fedavg`/`traffic_signed`, seed 0 (4) | `$SCRATCH/fedkan/results_fix` |
| `fedkan_fix_9d` (optional) | `h100:1` | 1:00:00 | `taylor_o1_h64` with `fedavg fedprox fednova traffic traffic_penalize traffic_signed`, plus `gru_fc_h64` (GRU only) with `fedavg`, seed 0 (7) | `$SCRATCH/fedkan/results_fix_9d` |

All: 5 rounds, test split, 15-min data. The 4-district job uses the dense GAT,
the 9-district one the neighbour-list GAT. Coefficients come from the existing
`results_week2/best_coef.json` and `results_week3/best_signed_coef.json` (the
script stops if either is missing). Async uses the default server learning rate
buffer / (2 x clients) (0.25 for 4 districts). Task lists are in `run_fix.sbatch`;
finished result files are skipped on a resubmit. Summaries:

```bash
module load python/3.11 && source ~/fedkan_env/bin/activate
python ccdb/summarize.py ~/scratch/fedkan/results_fix
python ccdb/summarize.py ~/scratch/fedkan/results_fix_9d
```

Each result json has a `model_fix` entry (`gat_self_loops`, `input_skip`) and,
for async, `async.server_lr`; `summarize.py` flags v8 STGNN runs (no `model_fix`)
in its details column.

## The v8 experiment (`submit_all.sh`)

The whole experiment runs on nibi from one command, `bash ccdb/submit_all.sh`;
nothing depends on Colab or Drive. It submits five jobs chained with Slurm
dependencies:

| order | job | file | what | tasks | results |
|---|---|---|---|---|---|
| 1 | `fedkan_search` | `run_signed_search.sbatch` | signed coefficient search for `traffic_signed`: 6 random sets in [-1.5, 1.5] (`np.random.default_rng(0)`, as in the week 3 notebook), 4 districts, `taylor_o1_h64`, seed 0, 3 rounds, **val** split | 6 GPU | `$SCRATCH/fedkan/results_week3/coef_search/s<i>.json` |
| 2 | `fedkan_pick` | `pick_signed.py` (in `submit_all.sh`) | lowest val MAE -> `best_signed_coef.json`, table -> `search.txt`; starts when all 6 search tasks succeeded | 1 CPU | `$SCRATCH/fedkan/results_week3/` |
| 3 | `fedkan_w3` | `run_week3_4d.sbatch` | week 3 on 4 districts: 7 aggs (`fedavg fedprox fedyogi fednova traffic traffic_penalize traffic_signed`) x seeds 0, 1, 2, `taylor_o1_h64`, 5 rounds, test split | 21 GPU | `$SCRATCH/fedkan/results_week3` |
| 3 | `fedkan_9d` | `run_9districts.sbatch` | all 9 districts: the 7 aggs x seeds 0, 1, 2; buffered and staleness async for `fedavg` and `traffic_signed`; model baselines `fc_h64`, `bspline_h64` and `gru_fc_h64` (GRU only, no graph layers) for `fedavg` and `traffic_signed`, seed 0 | 31 GPU | `$SCRATCH/fedkan/results_9d` |
| 3 | `fedkan_w2seeds` | `run_week2_seeds.sbatch` | week 2 on 4 districts: heads `taylor_o1_h64`, `fc_h64` x aggs `fedavg traffic traffic_penalize` x seeds 0, 1, 2 | 18 GPU | `$SCRATCH/fedkan/results_week2` |

76 GPU tasks in all, plus the CPU pick. The three jobs in step 3 start once the
pick has succeeded (`afterok`) and run side by side.

Each GPU task is one run on one GPU (`--mem=32G --time=3:00:00`). Nibi
rejects a bare `--gpus-per-node=1`, so every job names the GPU type:

- `run_signed_search.sbatch`, `run_week3_4d.sbatch`, `run_week2_seeds.sbatch`
  (4 districts) and `run_pems.sbatch`:
  `#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_2g.20gb:1`, a 2g.20gb MIG
  slice of an H100 (20 GB), enough for these small graphs and quicker to get
  through the queue;
- `run_9districts.sbatch`: `#SBATCH --gpus-per-node=h100:1`, a whole 80 GB
  H100, since the 9 districts include the largest graphs (district 4, N = 2352).

A task whose result file already exists exits straight away, so running
`submit_all.sh` again only redoes what is missing. Results are written to a
temporary file and renamed when the run finishes, so a killed task never leaves
a file that looks finished. If a step fails, the jobs waiting on it are
cancelled (`--kill-on-invalid-dep=yes`) instead of sitting in the queue; fix the
cause and run `submit_all.sh` again.

Coefficients: `traffic` and `traffic_penalize` use
`results_week2/best_coef.json`, the week 2 pick on val
(`0.992,0.478,0.157,0.123,1.239,1.378`, floor 0.1). `submit_all.sh` writes that
file if it is not there. `traffic_signed` uses
`results_week3/best_signed_coef.json`, which the pick job writes.

`#SBATCH` lines can't read environment variables, so each `.sbatch` file
submits itself: `bash ccdb/run_9districts.sbatch` calls
`sbatch --account="$CCDB_ACCOUNT" ...` on its own file. Any extra arguments are
passed on to `sbatch` (for example `--array=0`). Each file can still be
submitted on its own this way.

## End to end

User `hagi1326`, account `def-sukhjit-ab`, cluster `nibi.alliancecan.ca`.
Alliance uses multifactor authentication, so approve the push or enter the code
whenever `ssh` or `scp` asks.

**1. Copy the code up** (PowerShell on your own machine):

```powershell
scp C:\Users\ayuub\Downloads\fedkan\fedkan_code_v9.zip hagi1326@nibi.alliancecan.ca:
```

The data is already on scratch:

```
~/scratch/fedkan/data_real/district_{3,5,6,10}/
~/scratch/fedkan/data_hold/district_{4,7,8,11,12}/
```

**2. Log in and unzip into `~/fedkan`:**

```bash
ssh hagi1326@nibi.alliancecan.ca
mkdir -p ~/fedkan && unzip -o ~/fedkan_code_v9.zip -d ~/fedkan
cd ~/fedkan/phase2
```

The zip holds `phase2/`, so the code lands in `~/fedkan/phase2`; `-o`
overwrites an older version in place.

**3. Set up the environment** (once; again only if the code needs new packages):

```bash
bash ccdb/setup.sh
```

`setup.sh` loads `python/3.11`, creates `~/fedkan_env`, installs torch and numpy
from the Alliance wheelhouse (`pip install --no-index`) and runs the unit tests.
They should end with `OK`.

**4. Submit everything:**

```bash
export CCDB_ACCOUNT=def-sukhjit-ab
bash ccdb/submit_all.sh
```

It checks that the 9 district folders and `~/fedkan_env` exist, writes
`results_week2/best_coef.json` if needed, and prints the five job IDs.

Optional, before step 4: time one 9-district round. Use a separate output folder
so this short run is never mistaken for a real result:

```bash
OUT=$SCRATCH/fedkan/timing ROUNDS=1 bash ccdb/run_9districts.sbatch --array=0
```

This needs `results_week3/best_signed_coef.json` only for `traffic_signed` tasks,
so task 0 (`fedavg`) runs without it. The `round  1 | ... | X min` line in
`~/scratch/fedkan/logs/fedkan_9d_<jobid>_0.out` gives the minutes per round.
Five rounds plus loading (about 5-8 min) must fit in 3 hours. If they don't,
submit with a cap (a full local epoch is about 383 batches of 64 per district),
which `submit_all.sh` passes on to the 9-district job:

```bash
MAX_TRAIN_BATCHES=200 bash ccdb/submit_all.sh
```

**5. Check on them:**

```bash
squeue -u hagi1326                       # PD = pending (waiting on a dependency or the queue), R = running
sacct -u hagi1326 -X --format=JobID%20,JobName,State,Elapsed,MaxRSS,ExitCode
tail -f ~/scratch/fedkan/logs/fedkan_9d_<jobid>_<task>.out
cat ~/scratch/fedkan/results_week3/search.txt     # once the pick has run
ls ~/scratch/fedkan/results_week3 ~/scratch/fedkan/results_9d ~/scratch/fedkan/results_week2
scancel <jobid>                          # cancel a whole array if needed
```

A task that failed or timed out just has no result file. Fix the cause and run
`bash ccdb/submit_all.sh` again; finished tasks are skipped.

**6. Summaries** (on nibi, once everything has finished):

```bash
cd ~/fedkan/phase2
module load python/3.11 && source ~/fedkan_env/bin/activate
python ccdb/summarize.py ~/scratch/fedkan/results_week3 --append ~/scratch/fedkan/results_week3/search.txt
python ccdb/summarize.py ~/scratch/fedkan/results_9d
python ccdb/summarize.py ~/scratch/fedkan/results_week2
```

Each writes `summary.txt` into the folder: mean ± sample std over seeds,
overall, per forecast step and per district (MAE, RMSE, MAPE, R2), plus
aggregation weights, local step counts and async staleness. The week 3 summary
ends with the signed search table. `summarize.py` needs only numpy, so it also
runs on your own machine.

**7. Copy the summaries back** (PowerShell on your own machine, not on nibi):

```powershell
mkdir C:\Users\ayuub\Downloads\fedkan\results\results_week3, C:\Users\ayuub\Downloads\fedkan\results\results_9d, C:\Users\ayuub\Downloads\fedkan\results\results_week2 -Force
scp hagi1326@nibi.alliancecan.ca:scratch/fedkan/results_week3/summary.txt C:\Users\ayuub\Downloads\fedkan\results\results_week3\
scp hagi1326@nibi.alliancecan.ca:scratch/fedkan/results_9d/summary.txt C:\Users\ayuub\Downloads\fedkan\results\results_9d\
scp hagi1326@nibi.alliancecan.ca:scratch/fedkan/results_week2/summary.txt C:\Users\ayuub\Downloads\fedkan\results\results_week2\
```

Scratch is not backed up and old files are purged, so also keep the run files
and logs:

```powershell
scp -r hagi1326@nibi.alliancecan.ca:scratch/fedkan/results_week3 hagi1326@nibi.alliancecan.ca:scratch/fedkan/results_9d hagi1326@nibi.alliancecan.ca:scratch/fedkan/results_week2 hagi1326@nibi.alliancecan.ca:scratch/fedkan/logs C:\Users\ayuub\Downloads\fedkan\results\
```

## Second dataset: PEMS04 and PEMS08

To check that the results carry over to another road network, the job
`run_pems.sbatch` (`fedkan_pems`, 24 GPU tasks) runs `fedavg fedprox traffic
traffic_signed` x seeds 0, 1, 2 x datasets `pems04 pems08`, `taylor_o1_h64`, 5
rounds, test split, on the same MIG slice as the 4-district jobs, with a 1-hour
limit per task (the graphs are small). It is not part
of `submit_all.sh`; submit it on its own.

The data are the standard ASTGCN / STSGCN versions: PEMS04 has 307 sensors and
16992 steps (2018-01-01 to 2018-02-28), PEMS08 has 170 sensors and 17856 steps
(2016-07-01 to 2016-08-31), both 5-min flow, plus a distance CSV of road
segments. `scripts/prepare_pems.py` downloads them from the copy in the ASTGCN
repository (`https://raw.githubusercontent.com/Davidham3/ASTGCN/master/data/PEMS04/pems04.npz`,
`.../PEMS04/distance.csv`, and the same for `PEMS08/pems08.npz`), and:

- builds the adjacency from the distance CSV with the same Gaussian kernel as the
  LargeST districts, `exp(-d^2 / (2 sigma^2))` with sigma the std of the
  distances, only on the listed road segments;
- splits each network into 4 clients by spatial clustering: k-means (seed 0,
  k-means++, 20 starts) on the spectral embedding of the adjacency (eigenvectors
  2..4 of the normalised, regularised adjacency, rows scaled to unit length);
- writes each client in the district format (`flow_temporal.npz` with the same
  6 channels and time encodings, `adjacency.npz`, `metadata.npz` with the
  original sensor ids, `info.json`), flow z-scored with the mean/std of the
  client's training span. The runner reads `client_*` folders as it reads
  `district_*` ones.

The road graphs are sparse and tree-like (PEMS04 is in 12 disconnected pieces),
so the clusters are uneven. With seed 0 the sizes were (computed locally) PEMS04
[246, 24, 27, 10] and PEMS08 [70, 50, 21, 29]; the script prints them, so check
that nibi gives the same. A sensor whose only roads go to other clients gets a
self loop so the GAT has something to attend to (6 in PEMS04 client 0, 1 in
PEMS08 client 0).

The data are used at their native 5-min resolution (`RESAMPLE=1`), as in the
PEMS literature, so the 5 forecast steps are 5 to 25 min ahead (`summarize.py`
labels them that way; the runner's own per-step printout always says 15-min
steps). `RESAMPLE=3 bash ccdb/run_pems.sbatch` would use 15-min steps like the
LargeST jobs; give it a different `OUT` so the two are not mixed.

`traffic` reads `results_week2/best_coef.json` and `traffic_signed` reads
`results_week3/best_signed_coef.json`, both written by the main pipeline, so
submit this once the pick job (`fedkan_pick`) has finished. The submit script
warns if either file is missing.

**1. Copy the code up** (PowerShell on your own machine), as in step 1 above:

```powershell
scp C:\Users\ayuub\Downloads\fedkan\fedkan_code_v9.zip hagi1326@nibi.alliancecan.ca:
```

**2. Unzip and prepare the data** (on nibi; the login nodes have internet, the
compute nodes don't, so run this on the login node; it takes under a minute):

```bash
ssh hagi1326@nibi.alliancecan.ca
mkdir -p ~/fedkan && unzip -o ~/fedkan_code_v9.zip -d ~/fedkan
cd ~/fedkan/phase2
module load python/3.11 && source ~/fedkan_env/bin/activate
python -m unittest discover -s tests
python scripts/prepare_pems.py --out $SCRATCH/fedkan
ls $SCRATCH/fedkan/data_pems04 $SCRATCH/fedkan/data_pems08
```

This writes `$SCRATCH/fedkan/data_pems04/client_0..3` and
`$SCRATCH/fedkan/data_pems08/client_0..3`, and keeps the downloads in
`$SCRATCH/fedkan/pems_raw/`. If the download fails, the script prints the URLs:
download them on your own machine and copy them into `pems_raw/` with these
names, then run the script again:

```powershell
scp pems04.npz hagi1326@nibi.alliancecan.ca:scratch/fedkan/pems_raw/pems04.npz
scp distance.csv hagi1326@nibi.alliancecan.ca:scratch/fedkan/pems_raw/pems04_distance.csv
# and pems08.npz -> pems_raw/pems08.npz, PEMS08 distance.csv -> pems_raw/pems08_distance.csv
```

**3. Submit:**

```bash
export CCDB_ACCOUNT=def-sukhjit-ab
bash ccdb/run_pems.sbatch
```

If the pick job is still queued or running, make the PEMS job wait for it:

```bash
bash ccdb/run_pems.sbatch --dependency=afterok:<pick job id> --kill-on-invalid-dep=yes
```

**4. Check and summarise:**

```bash
squeue -u hagi1326
tail -f ~/scratch/fedkan/logs/fedkan_pems_<jobid>_<task>.out
python ccdb/summarize.py ~/scratch/fedkan/results_pems/pems04
python ccdb/summarize.py ~/scratch/fedkan/results_pems/pems08
```

Task i is dataset i / 12 (pems04 first), seed (i % 12) / 4, agg i % 4. Results
go to `$SCRATCH/fedkan/results_pems/<dataset>/taylor_o1_h64_<agg>_s<seed>.json`.
Copy them back as in step 7:

```powershell
scp -r hagi1326@nibi.alliancecan.ca:scratch/fedkan/results_pems C:\Users\ayuub\Downloads\fedkan\results\
```

## Settings and notes

- The 9-district job uses `--gat neighbors`. The dense GAT builds (batch x 12) x
  N x N attention tensors, about 17 GB each for district 4 (N = 2352) at batch
  64, and keeps several of them for backward, so it can't fit on an 80 GB GPU.
  The neighbour form computes the same attention over each node's neighbours
  (at most 18 here). The 4-district jobs (search, week 3, week 2) keep the dense
  GAT, as in the notebooks.
- Model baselines (9-district tasks 25-30): `fc_h64` and `bspline_h64` swap only
  the head (same GAT -> GCN -> GRU backbone); `gru_fc_h64` is `--model gru`, a
  GRU over each sensor's own history with the `fc_h64` head and no graph layers,
  so it shows how much the GAT and GCN add.
- Host memory: the 9 districts at 15-min resolution take 6.9 GB as float32, and
  the loader streams each file so the 5-min data is never held in full. See
  "9 districts" in `README_PHASE2.md` for the measured peak.
- Seed-0 result files copied from Drive (the Colab runs) are skipped rather
  than rerun, since they have the same names. Leave them out to get every seed
  from nibi; runs on different GPUs are not bit-identical.
- Environment variables the jobs accept: `FEDKAN` (base folder, default
  `$SCRATCH/fedkan`), `DATA`, `OUT`, `VENV`. The 9-district job also takes
  `ROUNDS`, `BATCH`, `MAX_TRAIN_BATCHES`, `TRAFFIC_COEF_JSON` and
  `SIGNED_COEF_JSON`; the week 3 job takes `ROUNDS` and the two coefficient
  paths. See the header of each `.sbatch` file. Set `OUT` only when submitting
  one file by hand: `submit_all.sh` passes the environment to every job.
