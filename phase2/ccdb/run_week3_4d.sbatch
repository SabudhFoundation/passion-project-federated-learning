#!/bin/bash
#SBATCH --job-name=fedkan_w3
#SBATCH --array=0-20
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#
# Week 3 (colab_week3_aggregators.ipynb) on the cluster, with seeds:
#   4 districts (data_real: 3, 5, 6, 10), 15-min data, taylor_o1_h64, 5 rounds,
#   test split, dense GAT (as in the notebook)
#   aggs   fedavg fedprox fedyogi fednova traffic traffic_penalize traffic_signed
#   seeds  0, 1, 2
# = 21 tasks. Task i: agg i % 7, seed i / 7, so all seed-0 runs come first.
# Same flags and file names as the notebook, so a seed-0 file copied from Drive
# is skipped rather than rerun.
#
# traffic, traffic_penalize: $FEDKAN/results_week2/best_coef.json (submit_all.sh writes it)
# traffic_signed:            $FEDKAN/results_week3/best_signed_coef.json (ccdb/pick_signed.py)
#
# Submit from phase2/ with CCDB_ACCOUNT set (the script submits itself with
# --account=$CCDB_ACCOUNT, since #SBATCH lines cannot read environment variables):
#     export CCDB_ACCOUNT=def-...
#     bash ccdb/run_week3_4d.sbatch
#
# Environment (all optional): FEDKAN ($SCRATCH/fedkan), DATA ($FEDKAN/data_real),
# OUT ($FEDKAN/results_week3), TRAFFIC_COEF_JSON, SIGNED_COEF_JSON, ROUNDS (5),
# VENV ($HOME/fedkan_env).
# Finished result files are skipped, so a resubmit only reruns what is missing.

set -euo pipefail

FEDKAN="${FEDKAN:-$SCRATCH/fedkan}"

if [ -z "${SLURM_JOB_ID:-}" ]; then
    if [ -z "${CCDB_ACCOUNT:-}" ]; then
        echo "set CCDB_ACCOUNT first, e.g. export CCDB_ACCOUNT=def-yourpi" >&2
        exit 1
    fi
    PHASE2="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    mkdir -p "$FEDKAN/logs"
    exec sbatch --account="$CCDB_ACCOUNT" --chdir="$PHASE2" \
        --output="$FEDKAN/logs/%x_%A_%a.out" --export=ALL "$@" "${BASH_SOURCE[0]}"
fi

DATA="${DATA:-$FEDKAN/data_real}"
OUT="${OUT:-$FEDKAN/results_week3}"
TRAFFIC_COEF_JSON="${TRAFFIC_COEF_JSON:-$FEDKAN/results_week2/best_coef.json}"
SIGNED_COEF_JSON="${SIGNED_COEF_JSON:-$FEDKAN/results_week3/best_signed_coef.json}"
ROUNDS="${ROUNDS:-5}"
VENV="${VENV:-$HOME/fedkan_env}"

AGGS=(fedavg fedprox fedyogi fednova traffic traffic_penalize traffic_signed)
SEEDS=(0 1 2)

i=$SLURM_ARRAY_TASK_ID
AGG=${AGGS[$(( i % ${#AGGS[@]} ))]}
SEED=${SEEDS[$(( i / ${#AGGS[@]} ))]}
HEAD=taylor_o1_h64
NAME="${HEAD}_${AGG}_s${SEED}"

if [ -f "$OUT/$NAME.json" ]; then
    echo "skip $NAME: $OUT/$NAME.json exists"
    exit 0
fi

module load python/3.11
source "$VENV/bin/activate"
mkdir -p "$OUT"

coef_field() {   # coef_field file key default
    python -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get(sys.argv[2], sys.argv[3]))" "$1" "$2" "$3"
}
need() {
    if [ ! -f "$1" ]; then
        echo "missing $1 (see ccdb/README.md)" >&2
        exit 1
    fi
}

AGG_FLAGS=()
case "$AGG" in
    fedavg|fednova|fedyogi)
        AGG_FLAGS=(--agg "$AGG") ;;
    fedprox)
        AGG_FLAGS=(--agg fedprox --prox-mu 0.01) ;;
    traffic|traffic_penalize)
        need "$TRAFFIC_COEF_JSON"
        AGG_FLAGS=(--agg traffic "--agg-coef=$(coef_field "$TRAFFIC_COEF_JSON" coef '')"
                   --agg-floor "$(coef_field "$TRAFFIC_COEF_JSON" floor 0.1)")
        if [ "$AGG" = traffic_penalize ]; then AGG_FLAGS+=(--agg-penalize-instability); fi ;;
    traffic_signed)
        need "$SIGNED_COEF_JSON"
        AGG_FLAGS=(--agg traffic --agg-signed "--agg-coef=$(coef_field "$SIGNED_COEF_JSON" coef '')"
                   --agg-floor "$(coef_field "$SIGNED_COEF_JSON" floor 0.1)"
                   --agg-temp "$(coef_field "$SIGNED_COEF_JSON" temp 1.0)") ;;
esac

echo "task $i: $NAME | agg $AGG | seed $SEED | data $DATA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

TMP="$OUT/.tmp_${NAME}_${SLURM_JOB_ID}.json"
python run_federated_local.py --head taylor --taylor-order 1 --kan-hidden 64 \
    --data "$DATA" --resample 3 --batch-size 64 \
    --rounds "$ROUNDS" --seed "$SEED" --eval-split test \
    "${AGG_FLAGS[@]}" --out "$TMP"
mv "$TMP" "$OUT/$NAME.json"
echo "saved $OUT/$NAME.json"
