#!/usr/bin/env bash
# Run the test suite in the local conda env inr_pt: bash tests/run_tests_wsl.sh [pytest args]
set -o pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$REPO" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh
set +u
conda activate inr_pt || exit 1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} PYTHONDONTWRITEBYTECODE=1
# Run only the given test paths when any argument is an existing path (tests/x.py[::name]).
target=tests
for a in "$@"; do
    if [ -e "${a%%::*}" ]; then target=; break; fi
done
python -m pytest $target -q "$@"
