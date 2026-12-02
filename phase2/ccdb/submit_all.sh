#!/bin/bash
# Submit the whole experiment on nibi with one command, from phase2/:
#     export CCDB_ACCOUNT=def-sukhjit-ab
#     bash ccdb/submit_all.sh
#
#   1. run_signed_search.sbatch  6 GPU tasks   signed coefficient search (val split)
#   2. pick                      1 CPU task    ccdb/pick_signed.py -> results_week3/best_signed_coef.json
#                                              (starts when every search task succeeded)
#   3. run_week3_4d.sbatch      21 GPU tasks   \
#      run_9districts.sbatch    31 GPU tasks    } start when the pick succeeded
#      run_week2_seeds.sbatch   18 GPU tasks   /
#
# Before submitting it writes $FEDKAN/results_week2/best_coef.json (the week 2
# coefficients, picked on val in colab_week2_aggregator.ipynb) if it is not there.
# Every task skips a run whose result file exists, so running this again only
# redoes what is missing (the search tasks that finished exit at once and the pick
# reruns in a minute). If a step fails, the jobs waiting on it are cancelled
# (--kill-on-invalid-dep=yes); fix the cause and run this again.
#
# Environment: CCDB_ACCOUNT (required), FEDKAN ($SCRATCH/fedkan), VENV
# ($HOME/fedkan_env), plus anything the .sbatch files take (e.g. MAX_TRAIN_BATCHES
# for the 9-district job), which is passed on with --export=ALL.

set -euo pipefail

if [ -z "${CCDB_ACCOUNT:-}" ]; then
    echo "set CCDB_ACCOUNT first: export CCDB_ACCOUNT=def-sukhjit-ab" >&2
    exit 1
fi
FEDKAN="${FEDKAN:-$SCRATCH/fedkan}"
VENV="${VENV:-$HOME/fedkan_env}"
export FEDKAN VENV
PHASE2="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PHASE2"

# inputs
fail=0
for d in data_real/district_3 data_real/district_5 data_real/district_6 data_real/district_10 \
         data_hold/district_4 data_hold/district_7 data_hold/district_8 data_hold/district_11 \
         data_hold/district_12; do
    if [ ! -d "$FEDKAN/$d" ]; then
        echo "missing $FEDKAN/$d" >&2
        fail=1
    fi
done
if [ ! -f "$VENV/bin/activate" ]; then
    echo "missing $VENV (run bash ccdb/setup.sh first)" >&2
    fail=1
fi
[ "$fail" = 0 ] || exit 1

WEEK2_COEF="$FEDKAN/results_week2/best_coef.json"
mkdir -p "$FEDKAN/logs" "$FEDKAN/results_week2" "$FEDKAN/results_week3/coef_search"
if [ ! -f "$WEEK2_COEF" ]; then
    cat > "$WEEK2_COEF" <<'EOF'
{
  "coef": "0.992,0.478,0.157,0.123,1.239,1.378",
  "floor": 0.1,
  "source": "week 2 pick on val MAE (colab_week2_aggregator.ipynb), written by ccdb/submit_all.sh"
}
EOF
    echo "wrote $WEEK2_COEF"
else
    echo "using $WEEK2_COEF"
fi
cat "$WEEK2_COEF"
echo

jobid() { echo "${1%%;*}"; }   # sbatch --parsable prints <id> or <id>;<cluster>

SEARCH=$(jobid "$(bash ccdb/run_signed_search.sbatch --parsable)")

PICK=$(jobid "$(sbatch --parsable --account="$CCDB_ACCOUNT" --job-name=fedkan_pick \
    --dependency="afterok:$SEARCH" --kill-on-invalid-dep=yes \
    --time=0:15:00 --cpus-per-task=1 --mem=2G --chdir="$PHASE2" \
    --output="$FEDKAN/logs/%x_%j.out" --export=ALL <<EOF
#!/bin/bash
set -euo pipefail
module load python/3.11
source "$VENV/bin/activate"
python ccdb/pick_signed.py "$FEDKAN/results_week3/coef_search"
EOF
)")

AFTER_PICK=(--dependency="afterok:$PICK" --kill-on-invalid-dep=yes)
W3=$(jobid "$(bash ccdb/run_week3_4d.sbatch --parsable "${AFTER_PICK[@]}")")
D9=$(jobid "$(bash ccdb/run_9districts.sbatch --parsable "${AFTER_PICK[@]}")")
W2=$(jobid "$(bash ccdb/run_week2_seeds.sbatch --parsable "${AFTER_PICK[@]}")")

cat <<EOF
submitted
  $SEARCH  fedkan_search   signed coefficient search, 6 GPU tasks  -> $FEDKAN/results_week3/coef_search
  $PICK  fedkan_pick     pick on val MAE, CPU, after $SEARCH    -> $FEDKAN/results_week3/best_signed_coef.json
  $W3  fedkan_w3       week 3, 4 districts, 21 GPU tasks, after $PICK  -> $FEDKAN/results_week3
  $D9  fedkan_9d       9 districts, 31 GPU tasks, after $PICK  -> $FEDKAN/results_9d
  $W2  fedkan_w2seeds  week 2, 18 GPU tasks, after $PICK       -> $FEDKAN/results_week2

watch them:
  squeue -u \$USER
  sacct -X -j $SEARCH,$PICK,$W3,$D9,$W2 --format=JobID%20,JobName,State,Elapsed,ExitCode
logs: $FEDKAN/logs/<job name>_<job id>_<task>.out
EOF
