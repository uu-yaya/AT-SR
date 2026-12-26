#!/bin/bash
# 参数依次为原始 Formal 归档、项目 Python（均使用绝对路径）。
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
x="$(cd "$1" && pwd -P)"
py="${2:?Provide absolute path to Python}"
base=experiments/alarm_grid
work="$base/workdir"
mkdir -p "$work/logs"
export PYTHONPATH="$PWD:$PWD/models:$x/env" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if ! (set -C; echo "$$" > "$work/active.pid") 2>/dev/null; then
    echo "Check existing process in $work/active.pid before resuming." >&2
    exit 1
fi
trap 'rm -f "$work/active.pid"' EXIT
stage() {
    local id=$1
    shift
    echo "$(date) $id begin"
    if ! "$@" >> "$work/logs/$id.log" 2>&1; then
        tail -25 "$work/logs/$id.log" >&2
        echo "$(date) $id FAILED" >&2
        exit 1
    fi
    echo "$(date) $id OK"
}
stage register "$py" -Bu -m utils.experiment.grid_entry register "$x"
bash "$base/validate.sh" "$x" "$py"
stage select "$py" -Bu -m utils.experiment.grid_select
tail -1 "$work/logs/select.log"
for pair in 'registration.json training.json' 'selection.lock selection.lock'; do
    read -r from to <<< "$pair"
    if [ ! -e "$base/results/$to" ]; then
        cp -n "$work/$from" "$base/results/$to"
    fi
    cmp "$work/$from" "$base/results/$to"
done
stage sensitivity "$py" -Bu -m utils.experiment.grid_sensitivity
if [ ! -f "$base/results/validation_qa.json" ]; then
    deps="$(dirname "$x")/2026-12-23_AT-SR_骨架与识别综合对比/proof/deps"
    PYTHONPATH="$deps:$PYTHONPATH" "$py" -B "$base/plot.py" > "$work/logs/plot.log" 2>&1 || echo "See plot.log for figure dependency check"
fi
order=$("$py" -B -c 'from utils.experiment.grid_entry import PLAN; print(*PLAN["order_bp"])')
for k in $order; do
    arm="$(printf 'bp%03d' "$k")"
    root="$work/$arm"
    if [ ! -f "$root/cleanup.json" ]; then
        for step in pad local features observe metrics infer scores timing; do
            stage "$k-$step" "$py" -Bu -m utils.experiment.grid_entry "$step" "$x" "$k"
        done
    fi
    stage "$k-review" "$py" -Bu -m utils.experiment.grid_review "$x" "$k" --compact
done
stage combined "$py" -Bu -m utils.experiment.grid_review
tail -1 "$work/logs/combined.log"
