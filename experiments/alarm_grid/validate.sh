#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
x="$(cd "$1" && pwd -P)"
py="$2"
export PYTHONPATH="$PWD:$PWD/models:$x/env" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
base=experiments/alarm_grid/workdir
mkdir -p "$base/logs"
for k in $("$py" -B -c 'from utils.experiment.grid_entry import PLAN; print(*PLAN["order_bp"])'); do
    root="$base/$(printf 'bp%03d' "$k")"
    if [ ! -f "$root/pad/calibration-pin.json" ]; then
        "$py" -Bu -m utils.experiment.grid_entry fit "$x" "$k" >> "$base/logs/$k-fit.log" 2>&1
    fi
    if [ ! -f "$root/validation/summary.json" ]; then
        echo "$(date) validation $k"
        "$py" -Bu -m utils.experiment.grid_entry validation "$x" "$k" >> "$base/logs/$k-validation.log" 2>&1 || { tail -18 "$base/logs/$k-validation.log"; exit 1; }
    fi
done
