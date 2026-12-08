#!/bin/bash
# Re-run on the fixed model (v9) only what is needed today. From phase2/:
#     export CCDB_ACCOUNT=def-sukhjit-ab
#     bash ccdb/submit_fix.sh            # 4 districts, 31 tasks
#     bash ccdb/submit_fix.sh --with-9d  # also the optional 9-district job, 7 tasks
#
#   fedkan_fix_4d  31 tasks on nvidia_h100_80gb_hbm3_2g.20gb:1, 0:45:00 each
#                  -> $FEDKAN/results_fix
#                  heads (taylor_o1_h64, taylor_o2_h16, fc_h64, bspline_h64) with
#                  fedavg x seeds 0,1,2; taylor_o1_h64 with fedprox, fednova,
#                  traffic, traffic_penalize, traffic_signed x seeds 0,1,2; async
#                  buffered and staleness for fedavg and traffic_signed, seed 0
#   fedkan_fix_9d  7 tasks on h100:1, 1:00:00 each -> $FEDKAN/results_fix_9d
#                  taylor_o1_h64 with fedavg, fedprox, fednova, traffic,
#                  traffic_penalize, traffic_signed, plus gru_fc_h64 fedavg, seed 0
#
# Task lists: ccdb/run_fix.sbatch. Uses the coefficient files from the v8 runs:
# $FEDKAN/results_week2/best_coef.json and $FEDKAN/results_week3/best_signed_coef.json.
# Finished result files are skipped, so running this again only redoes what is missing.
# Extra arguments after --with-9d (or instead of it) are passed on to sbatch.

set -euo pipefail

if [ -z "${CCDB_ACCOUNT:-}" ]; then
    echo "set CCDB_ACCOUNT first: export CCDB_ACCOUNT=def-sukhjit-ab" >&2
    exit 1
fi
WITH_9D=0
if [ "${1:-}" = "--with-9d" ]; then
    WITH_9D=1
    shift
fi
FEDKAN="${FEDKAN:-$SCRATCH/fedkan}"
VENV="${VENV:-$HOME/fedkan_env}"
export FEDKAN VENV
PHASE2="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PHASE2"

fail=0
need() { if [ ! -e "$1" ]; then echo "missing $1" >&2; fail=1; fi; }
for d in district_3 district_5 district_6 district_10; do need "$FEDKAN/data_real/$d"; done
if [ "$WITH_9D" = 1 ]; then
    for d in district_4 district_7 district_8 district_11 district_12; do need "$FEDKAN/data_hold/$d"; done
fi
need "$FEDKAN/results_week2/best_coef.json"
need "$FEDKAN/results_week3/best_signed_coef.json"
need "$VENV/bin/activate"
[ "$fail" = 0 ] || exit 1
echo "traffic coef:        $(tr -d '\n' < "$FEDKAN/results_week2/best_coef.json")"
echo "traffic_signed coef: $(tr -d '\n' < "$FEDKAN/results_week3/best_signed_coef.json")"

mkdir -p "$FEDKAN/logs"
jobid() { echo "${1%%;*}"; }   # sbatch --parsable prints <id> or <id>;<cluster>
submit() {   # submit <set> <array> <gpu> <time> [sbatch args...]
    local set=$1 array=$2 gpu=$3 time=$4
    shift 4
    jobid "$(FIX_SET=$set sbatch --parsable --account="$CCDB_ACCOUNT" --chdir="$PHASE2" \
        --job-name="fedkan_fix_$set" --array="$array" --gpus-per-node="$gpu" --time="$time" \
        --output="$FEDKAN/logs/%x_%A_%a.out" --export=ALL "$@" ccdb/run_fix.sbatch)"
}

J4=$(submit 4d 0-30 nvidia_h100_80gb_hbm3_2g.20gb:1 0:45:00 "$@")
echo "submitted $J4  fedkan_fix_4d  31 tasks -> $FEDKAN/results_fix"
JOBS=$J4
if [ "$WITH_9D" = 1 ]; then
    J9=$(submit 9d 0-6 h100:1 1:00:00 "$@")
    echo "submitted $J9  fedkan_fix_9d   7 tasks -> $FEDKAN/results_fix_9d"
    JOBS="$JOBS,$J9"
fi

cat <<EOF

watch them:
  squeue -u \$USER
  sacct -X -j $JOBS --format=JobID%20,JobName,State,Elapsed,ExitCode
logs: $FEDKAN/logs/fedkan_fix_<set>_<job id>_<task>.out
summaries once finished:
  python ccdb/summarize.py $FEDKAN/results_fix
  python ccdb/summarize.py $FEDKAN/results_fix_9d
EOF
