#!/bin/sh
# 从同一合成 P6 签收复算、独立绘图并试排。其余核查和恢复方式见同名指南。
set -eu
if [ "$#" -lt 6 ]; then
    echo "usage: sh package-verify.sh RECEIPT SHA256 TEMPLATE DRAW_PYTHON PROOF_PYTHON OUTPUT [options]" >&2
    exit 2
fi
receipt=$1
pin=$2
template=$3
draw=$4
proof=$5
output=$6
shift 6
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd -P)
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo"
exec "$repo/.venv/bin/atsr-score" --verify-presentation-package \
    --receipt "$receipt" --receipt-sha256 "$pin" --template "$template" \
    --drawing-python "$draw" --proof-python "$proof" --output-root "$output" "$@"
