#!/bin/bash
# One-time setup on nibi (or any Alliance cluster), run on a login node from phase2/:
#     bash ccdb/setup.sh
# Creates a virtualenv with torch and numpy from the Alliance wheelhouse
# (--no-index: no PyPI downloads), then runs the unit tests.
set -euo pipefail

VENV="${VENV:-$HOME/fedkan_env}"

module load python/3.11

if [ ! -d "$VENV" ]; then
    virtualenv --no-download "$VENV"
fi
source "$VENV/bin/activate"

pip install --no-index --upgrade pip
pip install --no-index torch numpy

python -c "import sys, torch, numpy; print('python', sys.version.split()[0], '| torch', torch.__version__, '| numpy', numpy.__version__)"

cd "$(dirname "$0")/.."
python -m unittest discover -s tests

echo
echo "virtualenv ready at $VENV"
echo "jobs load it with: module load python/3.11 && source $VENV/bin/activate"
