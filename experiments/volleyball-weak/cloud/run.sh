#!/usr/bin/env bash
# 仅在已核实的云端实例执行。评分仅在本地进行。
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
[[ $(uname -sm) == "Linux x86_64" ]] || exit 1
action=${1:?install|train|resume|predict|status|audit-train|audit-predict}
cloud=experiments/volleyball-weak/cloud
cert=experiments/volleyball-weak/frozen/verification.json
runner=utils.experiment.volleyball_weak.runner
export TZ=Asia/Shanghai OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
py="$PWD/.venv/bin/python"
if [[ "$action" == status ]]; then
    if [[ -x "$py" ]]; then "$py" "$cloud/process.py" status; fi
    if [[ -e ../job.lock ]] && ! flock -n ../job.lock true; then echo busy; else echo idle; fi
    if [[ -f runs/monitor.jsonl ]]; then tail -n 1 runs/monitor.jsonl; fi
    exit 0
fi
exec 9>../job.lock
flock -n 9 || { echo 'Job in progress'; exit 1; }
sha256sum -c --quiet files.sha256
core=$(awk '{print $1}' ../core.sha256)
[[ "$core" =~ ^[a-f0-9]{64}$ && "$PWD" == */atsr-ws41-"$core"/app ]] || exit 1
[[ $(sha256sum ../core.tar.gz | awk '{print $1}') == "$core" ]] || exit 1
if [[ "$action" == install ]]; then
    [[ ! -e runs/train && ! -e runs/predict ]] || exit 1
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
    [[ $(df -Pk . | awk 'END {print $4}') -gt 36700160 ]] || exit 1
    export UV_CACHE_DIR="$PWD/.cache-uv" UV_NO_CONFIG=1 UV_NO_PROGRESS=1 UV_PYTHON_DOWNLOADS=never UV_OFFLINE=1
    mkdir -p runtime runs
    if [[ ! -x runtime/python/bin/python3.11 ]]; then
        tar -xzf bootstrap/python311.tar.gz -C runtime
    fi
    uv="$PWD/bootstrap/uv"
    "$uv" --version | grep -F 'uv 0.11.7'
    if [[ ! -x "$py" ]]; then
        "$uv" venv --python "$PWD/runtime/python/bin/python3.11" .venv
    fi
    "$py" "$cloud/process.py" inputs train
    (cd .. && sha256sum -c --quiet wheelhouse.sha256 train.sha256)
    "$py" -I - <<'PY'
from pathlib import Path
import re
import platform
assert platform.python_version() == "3.11.9"
req = Path("bootstrap/requirements.txt").read_text()
build = re.search(r"^setuptools==[^\n]*(?:\n\s+--hash=[^\n]+)+", req, re.M)
assert build
Path("runtime/build.txt").write_text(build[0]+"\n")
PY
    for req in runtime/build.txt bootstrap/requirements.txt; do
        "$uv" pip install --python "$py" --offline --no-index --find-links "$PWD/../wheelhouse" \
            --require-hashes --no-deps --no-build-isolation -r "$req"
    done
    "$uv" pip check --python "$py"
    "$uv" pip freeze --python "$py" > runs/installed.txt
fi
diff -u bootstrap/expected-linux.txt runs/installed.txt
export PYTHONPATH="$PWD:$PWD/models"
"$py" -B -m utils.experiment.volleyball_weak.freeze --installed
probe=("$py" -B "$cloud/probe.py" --device cuda --output runs/probe.json)
if [[ "$action" == install && ! -e runs/probe.json ]]; then
    "$py" -B "$cloud/data.py" verify train
    "${probe[@]}"
fi
"${probe[@]}" --check
if [[ "$action" == install ]]; then
    echo "Ready for WS-41 training"
    exit 0
fi
phase=train
args=()
case "$action" in
    train|resume)
        [[ ! -e runs/train-audit.json && ! -e runs/predict && ! -e ../predict.tar.gz ]] || exit 1
        "$py" "$cloud/data.py" verify train
        if [[ "$action" == resume ]]; then args+=(--resume); fi
        "$py" "$cloud/process.py" monitor "$action" -m "$runner.training" train --verification "$cert" \
            --output runs/train --device cuda --authorize-train "${args[@]}"
        ;;
    audit-train) [[ ! -e runs/predict ]] || exit 1 ;;
    predict)
        [[ -f runs/train-audit.json && ! -e runs/predict ]] || exit 1
        "$py" "$cloud/process.py" check train "$core" .
        "$py" "$cloud/process.py" inputs predict
        (cd .. && sha256sum -c --quiet predict.sha256)
        if [[ ! -e ../predict.ready ]]; then
            tar -xzf ../predict.tar.gz --keep-old-files
            touch ../predict.ready
        fi
        "$py" "$cloud/data.py" verify predict
        "$py" "$cloud/process.py" monitor predict -m "$runner.recognition" predict --verification "$cert" \
            --training-dir runs/train --output runs/predict --device cuda --authorize-predict
        phase=predict ;;
    audit-predict) phase=predict ;;
    *) exit 2 ;;
esac
audit="runs/$phase-audit.json"
args=(--train runs/train --output "$audit")
if [[ "$phase" == predict ]]; then args+=(--pred runs/predict); fi
if [[ ! -e "$audit" ]]; then
    rc=0
    "$py" "$cloud/verify_results.py" "${args[@]}" || rc=$?
    if [[ "$rc" != 0 && "$rc" != 2 ]]; then exit "$rc"; fi
fi
"$py" "$cloud/process.py" seal "$phase" "$core" .
"$py" -c 'import json,sys; sys.exit(2 if json.load(open(sys.argv[1]))["review_required"] else 0)' "$audit"
