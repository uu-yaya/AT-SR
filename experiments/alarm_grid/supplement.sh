#!/bin/bash
# 只有 11 档的 Formal 复核完成后才进行补测。先完成全部盲预测，评分另启进程。
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
x="$(cd "$1" && pwd -P)"
py="${2:?Provide absolute path to Python}"
base=experiments/alarm_grid
work="$base/workdir"
export PYTHONPATH="$PWD:$PWD/models:$x/env" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
test -s "$base/results/final.json"
if ! (set -C; echo "$$" > "$work/supplement.pid") 2>/dev/null; then
    echo "Check $work/supplement.pid" >&2
    exit 1
fi
trap 'rm -f "$work/supplement.pid"' EXIT
order=$("$py" -B -c 'from utils.experiment.grid_entry import PLAN; print(*PLAN["order_bp"])')
for k in $order; do
  echo "$(date) supplement $k begin"
  log="$work/logs/$k-extra.log"
  "$py" -Bu -m utils.experiment.grid_supplement "$x" "$k" >> "$log" 2>&1 || { tail -25 "$log"; exit 1; }
  echo "$(date) supplement $k OK"
done
"$py" -Bu -m utils.experiment.grid_extra_score "$x"
