#!/bin/bash
#SBATCH --job-name=fedkan_9d
#SBATCH --array=0-30
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#
# Week 3 on all 9 LargeST districts (3,4,5,6,7,8,10,11,12), Taylor KAN o1 h64
# (plus head and model baselines), 15-min data, 5 rounds, scored on the test split.
#
#   tasks  0-20  7 aggs x seeds 0,1,2, sync:
#                fedavg fedprox fedyogi fednova traffic traffic_penalize traffic_signed
#                (task i: agg i % 7, seed i / 7, so all seed-0 runs come first)
#   tasks 21-24  async at seed 0: fedavg buffered, fedavg staleness,
#                traffic_signed buffered, traffic_signed staleness
#                (the sync runs of these two are tasks 0 and 6)
#   tasks 25-30  model baselines at seed 0, sync, fedavg and traffic_signed each:
#                fc_h64 (MLP head), bspline_h64 (B-spline KAN head, grid 8, order 3),
#                gru_fc_h64 (GRU -> fc_h64 head, no GAT/GCN: --model gru)
#
# Submit from phase2/ with CCDB_ACCOUNT set; the script submits itself with
# --account=$CCDB_ACCOUNT (#SBATCH lines cannot read environment variables):
#     export CCDB_ACCOUNT=def-...
#     bash ccdb/run_9districts.sbatch                # all 31 tasks
#     bash ccdb/run_9districts.sbatch --array=0      # just one task (timing check)
#
# Environment (all optional):
#   FEDKAN       base folder, default $SCRATCH/fedkan
#   DATA         default $FEDKAN/data_real,$FEDKAN/data_hold
#   OUT          default $FEDKAN/results_9d
#   TRAFFIC_COEF_JSON  default $FEDKAN/results_week2/best_coef.json  (traffic, traffic_penalize)
#   SIGNED_COEF_JSON   default $FEDKAN/results_week3/best_signed_coef.json  (traffic_signed)
#   ROUNDS (5), BATCH (64), MAX_TRAIN_BATCHES (0 = full epoch), VENV ($HOME/fedkan_env)
# Finished result files are skipped, so a resubmit only reruns what is missing.

set -euo pipefail

FEDKAN="${FEDKAN:-$SCRATCH/fedkan}"

if [ -z "${SLURM_JOB_ID:-}" ]; then
    # not inside a job: submit this file
    if [ -z "${CCDB_ACCOUNT:-}" ]; then
        echo "set CCDB_ACCOUNT first, e.g. export CCDB_ACCOUNT=def-yourpi" >&2
        exit 1
    fi
    PHASE2="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    mkdir -p "$FEDKAN/logs"
    exec sbatch --account="$CCDB_ACCOUNT" --chdir="$PHASE2" \
        --output="$FEDKAN/logs/%x_%A_%a.out" --export=ALL "$@" "${BASH_SOURCE[0]}"
fi

DATA="${DATA:-$FEDKAN/data_real,$FEDKAN/data_hold}"
OUT="${OUT:-$FEDKAN/results_9d}"
TRAFFIC_COEF_JSON="${TRAFFIC_COEF_JSON:-$FEDKAN/results_week2/best_coef.json}"
SIGNED_COEF_JSON="${SIGNED_COEF_JSON:-$FEDKAN/results_week3/best_signed_coef.json}"
ROUNDS="${ROUNDS:-5}"
BATCH="${BATCH:-64}"
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
VENV="${VENV:-$HOME/fedkan_env}"

module load python/3.11
source "$VENV/bin/activate"
mkdir -p "$OUT"

AGGS=(fedavg fedprox fedyogi fednova traffic traffic_penalize traffic_signed)
SEEDS=(0 1 2)
ASYNC=("fedavg buffered" "fedavg staleness" "traffic_signed buffered" "traffic_signed staleness")
BASELINES=("fc_h64 fedavg" "fc_h64 traffic_signed" "bspline_h64 fedavg" "bspline_h64 traffic_signed"
           "gru_fc_h64 fedavg" "gru_fc_h64 traffic_signed")
declare -A HEAD_FLAGS=(
    [taylor_o1_h64]="--head taylor --taylor-order 1 --kan-hidden 64"
    [fc_h64]="--head fc --kan-hidden 64"
    [bspline_h64]="--head bspline --grid-size 8 --spline-order 3 --kan-hidden 64"
    [gru_fc_h64]="--model gru --head fc --kan-hidden 64"
)

i=$SLURM_ARRAY_TASK_ID
n_sync=$(( ${#AGGS[@]} * ${#SEEDS[@]} ))
n_async=${#ASYNC[@]}
HEAD=taylor_o1_h64
MODE=sync
SEED=0
if [ "$i" -lt "$n_sync" ]; then
    AGG=${AGGS[$(( i % ${#AGGS[@]} ))]}
    SEED=${SEEDS[$(( i / ${#AGGS[@]} ))]}
elif [ "$i" -lt $(( n_sync + n_async )) ]; then
    read -r AGG MODE <<< "${ASYNC[$(( i - n_sync ))]}"
else
    read -r HEAD AGG <<< "${BASELINES[$(( i - n_sync - n_async ))]}"
fi

if [ "$MODE" = sync ]; then
    NAME="${HEAD}_${AGG}_s${SEED}"
else
    NAME="${HEAD}_${AGG}_${MODE}_s${SEED}"
fi
if [ -f "$OUT/$NAME.json" ]; then
    echo "skip $NAME: $OUT/$NAME.json exists"
    exit 0
fi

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
    fedavg|fedprox|fedyogi|fednova)
        AGG_FLAGS=(--agg "$AGG") ;;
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

echo "task $i: $NAME | head $HEAD | agg $AGG | mode $MODE | seed $SEED | data $DATA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

TMP="$OUT/.tmp_${NAME}_${SLURM_JOB_ID}.json"
python run_federated_local.py ${HEAD_FLAGS[$HEAD]} \
    --data "$DATA" --resample 3 --batch-size "$BATCH" --gat neighbors \
    --rounds "$ROUNDS" --seed "$SEED" --eval-split test --mode "$MODE" \
    --max-train-batches "$MAX_TRAIN_BATCHES" \
    "${AGG_FLAGS[@]}" --out "$TMP"
mv "$TMP" "$OUT/$NAME.json"
echo "saved $OUT/$NAME.json"
