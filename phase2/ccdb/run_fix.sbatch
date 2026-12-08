#!/bin/bash
#SBATCH --job-name=fedkan_fix
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#
# Re-runs on the fixed model (v9: GAT with self-loops + input skip in the STGNN,
# damped async server step). Submitted by ccdb/submit_fix.sh, which sets the GPU,
# time limit and array range per set; FIX_SET picks the task list.
#
# FIX_SET=4d  (31 tasks) 4 districts (data_real), 5 rounds, test split, dense GAT
#   tasks  0-11  heads with fedavg x seeds 0,1,2:
#                taylor_o1_h64, taylor_o2_h16, fc_h64, bspline_h64
#                (task i: head i % 4, seed i / 4)
#   tasks 12-26  taylor_o1_h64 with fedprox fednova traffic traffic_penalize
#                traffic_signed x seeds 0,1,2 (fedavg is in tasks 0-11)
#                (task 12+j: agg j % 5, seed j / 5)
#   tasks 27-30  async at seed 0, taylor_o1_h64, buffer 2, default server lr:
#                fedavg buffered, fedavg staleness,
#                traffic_signed buffered, traffic_signed staleness
#
# FIX_SET=9d  (7 tasks) 9 districts (data_real + data_hold), seed 0, 5 rounds,
#   test split, neighbour-list GAT
#   tasks 0-5    taylor_o1_h64 with fedavg fedprox fednova traffic
#                traffic_penalize traffic_signed
#   task  6      gru_fc_h64 (GRU only, no graph layers) with fedavg
#
# Environment (all optional): FEDKAN ($SCRATCH/fedkan), OUT (results_fix or
# results_fix_9d under $FEDKAN), DATA, TRAFFIC_COEF_JSON
# ($FEDKAN/results_week2/best_coef.json), SIGNED_COEF_JSON
# ($FEDKAN/results_week3/best_signed_coef.json), ROUNDS (5), BATCH (64),
# MAX_TRAIN_BATCHES (0 = full epoch), VENV ($HOME/fedkan_env).
# Finished result files are skipped, so a resubmit only reruns what is missing.

set -euo pipefail

FEDKAN="${FEDKAN:-$SCRATCH/fedkan}"
FIX_SET="${FIX_SET:?set FIX_SET=4d or 9d (use ccdb/submit_fix.sh)}"

case "$FIX_SET" in
    4d) DATA="${DATA:-$FEDKAN/data_real}"
        OUT="${OUT:-$FEDKAN/results_fix}"
        GAT=dense ;;
    9d) DATA="${DATA:-$FEDKAN/data_real,$FEDKAN/data_hold}"
        OUT="${OUT:-$FEDKAN/results_fix_9d}"
        GAT=neighbors ;;
    *)  echo "FIX_SET must be 4d or 9d, not $FIX_SET" >&2; exit 1 ;;
esac
TRAFFIC_COEF_JSON="${TRAFFIC_COEF_JSON:-$FEDKAN/results_week2/best_coef.json}"
SIGNED_COEF_JSON="${SIGNED_COEF_JSON:-$FEDKAN/results_week3/best_signed_coef.json}"
ROUNDS="${ROUNDS:-5}"
BATCH="${BATCH:-64}"
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
VENV="${VENV:-$HOME/fedkan_env}"

declare -A HEAD_FLAGS=(
    [taylor_o1_h64]="--head taylor --taylor-order 1 --kan-hidden 64"
    [taylor_o2_h16]="--head taylor --taylor-order 2 --kan-hidden 16"
    [fc_h64]="--head fc --kan-hidden 64"
    [bspline_h64]="--head bspline --grid-size 8 --spline-order 3 --kan-hidden 64"
    [gru_fc_h64]="--model gru --head fc --kan-hidden 64"
)

i=$SLURM_ARRAY_TASK_ID
HEAD=taylor_o1_h64
AGG=fedavg
MODE=sync
SEED=0
if [ "$FIX_SET" = 4d ]; then
    HEADS=(taylor_o1_h64 taylor_o2_h16 fc_h64 bspline_h64)
    AGGS=(fedprox fednova traffic traffic_penalize traffic_signed)
    ASYNC=("fedavg buffered" "fedavg staleness" "traffic_signed buffered" "traffic_signed staleness")
    n_heads=$(( ${#HEADS[@]} * 3 ))
    n_aggs=$(( ${#AGGS[@]} * 3 ))
    if [ "$i" -lt "$n_heads" ]; then
        HEAD=${HEADS[$(( i % ${#HEADS[@]} ))]}
        SEED=$(( i / ${#HEADS[@]} ))
    elif [ "$i" -lt $(( n_heads + n_aggs )) ]; then
        j=$(( i - n_heads ))
        AGG=${AGGS[$(( j % ${#AGGS[@]} ))]}
        SEED=$(( j / ${#AGGS[@]} ))
    else
        read -r AGG MODE <<< "${ASYNC[$(( i - n_heads - n_aggs ))]}"
    fi
else
    AGGS=(fedavg fedprox fednova traffic traffic_penalize traffic_signed)
    if [ "$i" -lt "${#AGGS[@]}" ]; then
        AGG=${AGGS[$i]}
    else
        HEAD=gru_fc_h64
    fi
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
    fedavg|fednova)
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

echo "fix $FIX_SET task $i: $NAME | head $HEAD | agg $AGG | mode $MODE | seed $SEED | data $DATA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

TMP="$OUT/.tmp_${NAME}_${SLURM_JOB_ID}.json"
python run_federated_local.py ${HEAD_FLAGS[$HEAD]} \
    --data "$DATA" --resample 3 --batch-size "$BATCH" --gat "$GAT" \
    --rounds "$ROUNDS" --seed "$SEED" --eval-split test --mode "$MODE" \
    --max-train-batches "$MAX_TRAIN_BATCHES" \
    "${AGG_FLAGS[@]}" --out "$TMP"
mv "$TMP" "$OUT/$NAME.json"
echo "saved $OUT/$NAME.json"
