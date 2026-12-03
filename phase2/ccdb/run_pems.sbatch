#!/bin/bash
#SBATCH --job-name=fedkan_pems
#SBATCH --array=0-23
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#
# Generalisation check on a second dataset: PEMS04 (307 sensors) and PEMS08
# (170 sensors), each split into 4 spatial clients by scripts/prepare_pems.py
# ($FEDKAN/data_pems04/client_0..3, $FEDKAN/data_pems08/client_0..3).
#   taylor_o1_h64, 5 rounds, test split, dense GAT, native 5-min data (RESAMPLE=1)
#   aggs      fedavg fedprox traffic traffic_signed
#   seeds     0, 1, 2
#   datasets  pems04, pems08
# = 24 tasks. Task i: dataset i / 12, seed (i % 12) / 4, agg i % 4, so all of
# pems04 comes first and seed 0 first within each dataset.
# Results: $OUT/<dataset>/taylor_o1_h64_<agg>_s<seed>.json, one folder per
# dataset so ccdb/summarize.py can summarise each on its own.
#
# traffic:        $FEDKAN/results_week2/best_coef.json (ccdb/submit_all.sh writes it)
# traffic_signed: $FEDKAN/results_week3/best_signed_coef.json (ccdb/pick_signed.py)
#
# Submit from phase2/ with CCDB_ACCOUNT set (the script submits itself with
# --account=$CCDB_ACCOUNT, since #SBATCH lines cannot read environment variables):
#     export CCDB_ACCOUNT=def-...
#     bash ccdb/run_pems.sbatch
#
# Environment (all optional): FEDKAN ($SCRATCH/fedkan), OUT ($FEDKAN/results_pems),
# TRAFFIC_COEF_JSON, SIGNED_COEF_JSON, ROUNDS (5), RESAMPLE (1: native 5-min;
# 3 gives 15-min steps like the LargeST jobs), VENV ($HOME/fedkan_env).
# Finished result files are skipped, so a resubmit only reruns what is missing.

set -euo pipefail

FEDKAN="${FEDKAN:-$SCRATCH/fedkan}"
TRAFFIC_COEF_JSON="${TRAFFIC_COEF_JSON:-$FEDKAN/results_week2/best_coef.json}"
SIGNED_COEF_JSON="${SIGNED_COEF_JSON:-$FEDKAN/results_week3/best_signed_coef.json}"
DATASETS=(pems04 pems08)

if [ -z "${SLURM_JOB_ID:-}" ]; then
    if [ -z "${CCDB_ACCOUNT:-}" ]; then
        echo "set CCDB_ACCOUNT first, e.g. export CCDB_ACCOUNT=def-yourpi" >&2
        exit 1
    fi
    for ds in "${DATASETS[@]}"; do
        if [ ! -f "$FEDKAN/data_$ds/client_0/flow_temporal.npz" ]; then
            echo "missing $FEDKAN/data_$ds (run: python scripts/prepare_pems.py --out $FEDKAN)" >&2
            exit 1
        fi
    done
    for f in "$TRAFFIC_COEF_JSON" "$SIGNED_COEF_JSON"; do
        if [ ! -f "$f" ]; then
            echo "warning: $f is not there yet; the tasks that need it fail unless it" \
                 "exists when they start (submit with --dependency=afterok:<job that writes it>)" >&2
        fi
    done
    PHASE2="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    mkdir -p "$FEDKAN/logs"
    exec sbatch --account="$CCDB_ACCOUNT" --chdir="$PHASE2" \
        --output="$FEDKAN/logs/%x_%A_%a.out" --export=ALL "$@" "${BASH_SOURCE[0]}"
fi

OUT="${OUT:-$FEDKAN/results_pems}"
ROUNDS="${ROUNDS:-5}"
RESAMPLE="${RESAMPLE:-1}"
VENV="${VENV:-$HOME/fedkan_env}"

AGGS=(fedavg fedprox traffic traffic_signed)
SEEDS=(0 1 2)
PER_DS=$(( ${#AGGS[@]} * ${#SEEDS[@]} ))

i=$SLURM_ARRAY_TASK_ID
DS=${DATASETS[$(( i / PER_DS ))]}
SEED=${SEEDS[$(( (i % PER_DS) / ${#AGGS[@]} ))]}
AGG=${AGGS[$(( i % ${#AGGS[@]} ))]}
HEAD=taylor_o1_h64
NAME="${HEAD}_${AGG}_s${SEED}"
DATA="$FEDKAN/data_$DS"
DS_OUT="$OUT/$DS"

if [ -f "$DS_OUT/$NAME.json" ]; then
    echo "skip $DS/$NAME: $DS_OUT/$NAME.json exists"
    exit 0
fi

module load python/3.11
source "$VENV/bin/activate"
mkdir -p "$DS_OUT"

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
    fedavg)
        AGG_FLAGS=(--agg fedavg) ;;
    fedprox)
        AGG_FLAGS=(--agg fedprox --prox-mu 0.01) ;;
    traffic)
        need "$TRAFFIC_COEF_JSON"
        AGG_FLAGS=(--agg traffic "--agg-coef=$(coef_field "$TRAFFIC_COEF_JSON" coef '')"
                   --agg-floor "$(coef_field "$TRAFFIC_COEF_JSON" floor 0.1)") ;;
    traffic_signed)
        need "$SIGNED_COEF_JSON"
        AGG_FLAGS=(--agg traffic --agg-signed "--agg-coef=$(coef_field "$SIGNED_COEF_JSON" coef '')"
                   --agg-floor "$(coef_field "$SIGNED_COEF_JSON" floor 0.1)"
                   --agg-temp "$(coef_field "$SIGNED_COEF_JSON" temp 1.0)") ;;
esac

echo "task $i: $DS/$NAME | agg $AGG | seed $SEED | data $DATA | resample $RESAMPLE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

TMP="$DS_OUT/.tmp_${NAME}_${SLURM_JOB_ID}.json"
python run_federated_local.py --head taylor --taylor-order 1 --kan-hidden 64 \
    --data "$DATA" --resample "$RESAMPLE" --batch-size 64 \
    --rounds "$ROUNDS" --seed "$SEED" --eval-split test \
    "${AGG_FLAGS[@]}" --out "$TMP"
mv "$TMP" "$DS_OUT/$NAME.json"
echo "saved $DS_OUT/$NAME.json"
