#!/bin/bash
#SBATCH --job-name=fedkan_w2seeds
#SBATCH --array=0-17
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#
# Week 2 (colab_week2_aggregator.ipynb) on the cluster: 4 districts
# (data_real: 3, 5, 6, 10), 15-min data, 5 rounds, test split,
#   heads  taylor_o1_h64, fc_h64
#   aggs   fedavg, traffic, traffic_penalize
#   seeds  0, 1, 2
# = 18 tasks. Task i: seed i / 6, head (i / 3) % 2, agg i % 3.
# Same flags and file names as the notebook, so the results drop straight into
# results_week2. A task whose result file already exists in
# $SCRATCH/fedkan/results_week2 exits without running, so seed-0 files copied
# from Drive (the Colab runs) are kept and not rerun.
#
# Needs $SCRATCH/fedkan/results_week2/best_coef.json (the coefficients the week 2
# notebook picked on the validation split); submit_all.sh writes it.
#
# Submit from phase2/ with CCDB_ACCOUNT set (the script submits itself with
# --account=$CCDB_ACCOUNT, since #SBATCH lines cannot read environment variables):
#     export CCDB_ACCOUNT=def-...
#     bash ccdb/run_week2_seeds.sbatch
#
# Environment (all optional): FEDKAN ($SCRATCH/fedkan), DATA ($FEDKAN/data_real),
# OUT ($FEDKAN/results_week2), VENV ($HOME/fedkan_env).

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
OUT="${OUT:-$FEDKAN/results_week2}"
VENV="${VENV:-$HOME/fedkan_env}"
COEF_JSON="$OUT/best_coef.json"

HEADS=(taylor_o1_h64 fc_h64)
declare -A HEAD_FLAGS=(
    [taylor_o1_h64]="--head taylor --taylor-order 1 --kan-hidden 64"
    [fc_h64]="--head fc --kan-hidden 64"
)
AGGS=(fedavg traffic traffic_penalize)

i=$SLURM_ARRAY_TASK_ID
SEED=$(( i / 6 ))
HEAD=${HEADS[$(( (i / 3) % 2 ))]}
AGG=${AGGS[$(( i % 3 ))]}
NAME="${HEAD}_${AGG}_s${SEED}"

if [ -f "$OUT/$NAME.json" ]; then
    echo "skip $NAME: $OUT/$NAME.json exists"
    exit 0
fi

module load python/3.11
source "$VENV/bin/activate"

AGG_FLAGS=(--agg fedavg)
if [ "$AGG" != fedavg ]; then
    if [ ! -f "$COEF_JSON" ]; then
        echo "missing $COEF_JSON (submit_all.sh writes it, see ccdb/README.md)" >&2
        exit 1
    fi
    COEF=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['coef'])" "$COEF_JSON")
    FLOOR=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('floor', 0.1))" "$COEF_JSON")
    AGG_FLAGS=(--agg traffic "--agg-coef=$COEF" --agg-floor "$FLOOR")
    if [ "$AGG" = traffic_penalize ]; then AGG_FLAGS+=(--agg-penalize-instability); fi
fi

echo "task $i: $NAME | data $DATA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

TMP="$OUT/.tmp_${NAME}_${SLURM_JOB_ID}.json"
python run_federated_local.py ${HEAD_FLAGS[$HEAD]} \
    --data "$DATA" --resample 3 --batch-size 64 \
    --rounds 5 --seed "$SEED" --eval-split test \
    "${AGG_FLAGS[@]}" --out "$TMP"
mv "$TMP" "$OUT/$NAME.json"
echo "saved $OUT/$NAME.json"
