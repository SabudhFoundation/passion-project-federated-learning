#!/bin/bash
#SBATCH --job-name=fedkan_search
#SBATCH --array=0-5
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#
# Signed coefficient search for traffic_signed (the search in
# colab_week3_aggregators.ipynb), on the VALIDATION split:
#   4 districts (data_real: 3, 5, 6, 10), 15-min data, taylor_o1_h64, seed 0,
#   3 rounds, --agg traffic --agg-signed, temperature 1, floor from week 2
# = 6 tasks, task i runs candidate set s<i>: 6 random (alpha, ..., eta) in
# [-1.5, 1.5] from np.random.default_rng(0), as in the notebook. The sets come
# from ccdb/pick_signed.py --coef-for i, so the search and the pick use one list.
# Results: $FEDKAN/results_week3/coef_search/s<i>.json. Then ccdb/pick_signed.py
# picks the lowest val MAE (submit_all.sh runs it as a dependent job).
#
# Needs $FEDKAN/results_week2/best_coef.json for the floor (submit_all.sh writes it).
#
# Submit from phase2/ with CCDB_ACCOUNT set (the script submits itself with
# --account=$CCDB_ACCOUNT, since #SBATCH lines cannot read environment variables):
#     export CCDB_ACCOUNT=def-...
#     bash ccdb/run_signed_search.sbatch
#
# Environment (all optional): FEDKAN ($SCRATCH/fedkan), DATA ($FEDKAN/data_real),
# OUT ($FEDKAN/results_week3/coef_search), TRAFFIC_COEF_JSON
# ($FEDKAN/results_week2/best_coef.json), VENV ($HOME/fedkan_env).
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
OUT="${OUT:-$FEDKAN/results_week3/coef_search}"
TRAFFIC_COEF_JSON="${TRAFFIC_COEF_JSON:-$FEDKAN/results_week2/best_coef.json}"
VENV="${VENV:-$HOME/fedkan_env}"
ROUNDS=3
SEED=0
TEMP=1.0

i=$SLURM_ARRAY_TASK_ID
NAME="s$i"
if [ -f "$OUT/$NAME.json" ]; then
    echo "skip $NAME: $OUT/$NAME.json exists"
    exit 0
fi
if [ ! -f "$TRAFFIC_COEF_JSON" ]; then
    echo "missing $TRAFFIC_COEF_JSON (submit_all.sh writes it, see ccdb/README.md)" >&2
    exit 1
fi

module load python/3.11
source "$VENV/bin/activate"
mkdir -p "$OUT"

COEF=$(python ccdb/pick_signed.py --coef-for "$i")
FLOOR=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('floor', 0.1))" "$TRAFFIC_COEF_JSON")

echo "task $i: $NAME | coef $COEF | floor $FLOOR | T $TEMP | data $DATA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

TMP="$OUT/.tmp_${NAME}_${SLURM_JOB_ID}.json"
# --agg-coef=... with '=' so argparse accepts a leading minus sign
python run_federated_local.py --head taylor --taylor-order 1 --kan-hidden 64 \
    --data "$DATA" --resample 3 --batch-size 64 \
    --rounds "$ROUNDS" --seed "$SEED" --eval-split val \
    --agg traffic --agg-signed --agg-temp "$TEMP" "--agg-coef=$COEF" --agg-floor "$FLOOR" \
    --out "$TMP"
mv "$TMP" "$OUT/$NAME.json"
echo "saved $OUT/$NAME.json"
