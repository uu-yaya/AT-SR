#!/bin/bash
# Usage: bash run.sh <Formal archive> <original grid worktree> [python]
set -euo pipefail
umask 077
task=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$task/../../.." && pwd -P)
archive=$(cd "${1:?Formal archive}" && pwd -P)
grid=$(cd "${2:?frozen PAD grid worktree}" && pwd -P)
py="${3:-$repo/.venv/bin/python}"
export PYTHONPATH="$grid:$grid/models:$archive/env" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$grid"
test -s experiments/alarm_grid/workdir/selection.lock
test "$(git rev-parse HEAD)" = "$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["grid_commit"])' "$task/plan.json")"
git diff --quiet HEAD -- utils atsr models experiments/alarm_grid/plan.json
mkdir -p "$task/workdir"
"$py" -Bu "$task/inputs.py" "$archive"
caffeinate -i "$py" -Bu "$task/predict.py" "$archive" | tee -a "$task/workdir/inference.log"
"$py" -Bu "$task/score.py" "$archive"
"$py" -Bu "$task/audit.py"
