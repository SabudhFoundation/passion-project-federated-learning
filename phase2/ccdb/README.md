# Running on the Alliance cluster (nibi)

Two array jobs:

| file | what | tasks |
|---|---|---|
| `run_week2_seeds.sbatch` | the rest of week 2: 4 districts, heads `taylor_o1_h64` and `fc_h64`, aggs `fedavg` / `traffic` / `traffic_penalize`, seeds 1 and 2 | 12, results in `$SCRATCH/fedkan/results_week2` |
| `run_9districts.sbatch` | week 3 on all 9 districts: 7 aggs x seeds 0, 1, 2 (sync), plus buffered and staleness async for `fedavg` and `traffic_signed` at seed 0 | 25, results in `$SCRATCH/fedkan/results_9d` |

Each task is one run on one GPU (`--gpus-per-node=1 --mem=32G --time=3:00:00`).
A task whose result file already exists exits straight away, so resubmitting a
job only reruns what is missing. Results are written to a temporary file and
renamed when the run finishes, so a killed task never leaves a file that looks
finished. `summarize.py` turns a results folder into `summary.txt`.

`#SBATCH` lines can't read environment variables, so each `.sbatch` file
submits itself: `bash ccdb/run_9districts.sbatch` calls
`sbatch --account="$CCDB_ACCOUNT" ...` on its own file. Any extra arguments are
passed on to `sbatch` (for example `--array=0`).

## What has to be on scratch first

```
~/scratch/fedkan/data_real/district_{3,5,6,10}/         (already there)
~/scratch/fedkan/data_hold/district_{4,7,8,11,12}/      (already there)
~/scratch/fedkan/results_week2/best_coef.json           week 2 coefficients (Drive), plus the finished seed-0 runs
~/scratch/fedkan/results_week3/best_signed_coef.json    signed coefficients from colab_week3_aggregators.ipynb (Drive)
```

`traffic` and `traffic_penalize` use `results_week2/best_coef.json`;
`traffic_signed` uses `results_week3/best_signed_coef.json`, so run the week 3
notebook's search first. A task whose coefficient file is missing stops with a
message and the other tasks are unaffected.

## Commands

**1. On your own machine:** download `fedkan/results_week2` and
`fedkan/results_week3` from Google Drive (into Downloads, say), then copy them up.
From PowerShell in the folder that holds them:

```bash
scp -r results_week2 results_week3 hagi1326@nibi.alliancecan.ca:scratch/fedkan/
```

**2. Log in** (Alliance uses multifactor authentication, so approve the push or
enter the code when asked):

```bash
ssh hagi1326@nibi.alliancecan.ca
```

**3. Clone the repo and set up the environment** (once). If the repository is
private, use a GitHub personal access token as the password, or an SSH key and
the `git@github.com:` URL.

```bash
cd ~
git clone --branch phase2/flower-taylor-kan https://github.com/SabudhFoundation/passion-project-federated-learning.git fedkan
cd ~/fedkan/phase2
bash ccdb/setup.sh
```

`setup.sh` loads `python/3.11`, creates `~/fedkan_env`, installs torch and numpy
from the Alliance wheelhouse (`pip install --no-index`) and runs the unit tests.
Later, to pick up new code: `cd ~/fedkan && git pull`.

**4. Check the inputs are in place:**

```bash
ls ~/scratch/fedkan/data_real ~/scratch/fedkan/data_hold
cat ~/scratch/fedkan/results_week2/best_coef.json ~/scratch/fedkan/results_week3/best_signed_coef.json
```

**5. Time one 9-district round first** (optional but recommended; a separate
output folder so this short run is never mistaken for a real result):

```bash
cd ~/fedkan/phase2
export CCDB_ACCOUNT=def-sukhjit-ab
OUT=$SCRATCH/fedkan/timing ROUNDS=1 bash ccdb/run_9districts.sbatch --array=0
```

When it finishes, the `round  1 | ... | X min` line in
`~/scratch/fedkan/logs/fedkan_9d_<jobid>_0.out` gives the minutes per round. Five
rounds plus loading (about 5-8 min for 9 districts) must fit in 3 hours. If they
don't, cap the round with `MAX_TRAIN_BATCHES` (a full local epoch is about 383
batches of 64 per district) and use the same cap for every task.

**6. Submit both jobs:**

```bash
cd ~/fedkan/phase2
export CCDB_ACCOUNT=def-sukhjit-ab
bash ccdb/run_week2_seeds.sbatch
bash ccdb/run_9districts.sbatch
# with a cap, if step 5 said so:
# MAX_TRAIN_BATCHES=200 bash ccdb/run_9districts.sbatch
```

**7. Check on them:**

```bash
squeue -u hagi1326                       # pending (PD) and running (R) tasks
sacct -u hagi1326 -X --format=JobID%20,JobName,State,Elapsed,MaxRSS,ExitCode
tail -f ~/scratch/fedkan/logs/fedkan_9d_<jobid>_<task>.out
ls ~/scratch/fedkan/results_9d ~/scratch/fedkan/results_week2
scancel <jobid>                          # cancel a whole array if needed
```

A task that failed or timed out just has no result file. Fix the cause and
resubmit the same command; finished tasks are skipped.

**8. Summaries** (on nibi, inside the environment):

```bash
cd ~/fedkan/phase2
module load python/3.11 && source ~/fedkan_env/bin/activate
python ccdb/summarize.py ~/scratch/fedkan/results_9d
python ccdb/summarize.py ~/scratch/fedkan/results_week2
```

Each writes `summary.txt` into the folder: mean ± sample std over seeds,
overall, per forecast step and per district (MAE, RMSE, MAPE, R2), plus
aggregation weights, local step counts and async staleness. `summarize.py`
needs only numpy, so it also runs on your own machine.

**9. Copy the results back** (run on your own machine, not on nibi):

```bash
scp -r hagi1326@nibi.alliancecan.ca:scratch/fedkan/results_9d .
scp -r hagi1326@nibi.alliancecan.ca:scratch/fedkan/results_week2 .
scp -r hagi1326@nibi.alliancecan.ca:scratch/fedkan/logs .
```

## Settings and notes

- The 9-district job uses `--gat neighbors`. The dense GAT builds (batch x 12) x
  N x N attention tensors, about 17 GB each for district 4 (N = 2352) at batch
  64, and keeps several of them for backward, so it can't fit on an 80 GB GPU.
  The neighbour form computes the same attention over each node's neighbours
  (at most 18 here). The week 2 job keeps the dense GAT, as in the notebook.
- Host memory: the 9 districts at 15-min resolution take 6.9 GB as float32, and
  the loader streams each file so the 5-min data is never held in full. See
  "9 districts" in `README_PHASE2.md` for the measured peak.
- Scratch is not backed up and old files are purged. Copy the results back once
  the jobs are done.
- Seeds 1 and 2 of week 2 run on a different GPU from the Colab T4 used for
  seed 0, so the runs are not bit-identical to what Colab would give. Each run
  is still a valid sample for mean ± std.
- Environment variables both jobs accept: `FEDKAN` (base folder, default
  `$SCRATCH/fedkan`), `DATA`, `OUT`, `VENV`. The 9-district job also takes
  `ROUNDS`, `BATCH`, `MAX_TRAIN_BATCHES`, `TRAFFIC_COEF_JSON` and
  `SIGNED_COEF_JSON`. See the header of each `.sbatch` file.
