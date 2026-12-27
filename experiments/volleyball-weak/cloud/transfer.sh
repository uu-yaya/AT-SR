#!/usr/bin/env bash
# 本地执行。只使用已验证主机的 SSH 包装器，不把本机凭据放进交付包。
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD:$PWD/models" PYTHONDONTWRITEBYTECODE=1 TZ=Asia/Shanghai
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
action=${1:?check|upload|install|train|resume|status|receive-train|add-predict|predict|receive-predict|score}
ws=experiments/volleyball-weak
cloud=$ws/cloud
base=$ws/workdir/ws41-a10-v1
rel=$base/release
core=$(awk '{print $1}' "$rel/core.sha256")
[[ "$core" =~ ^[a-f0-9]{64}$ ]] || exit 2
remote=atsr-ws41-$core
dest=$base/returns/$core
py="$PWD/.venv/bin/python"
if [[ "$action" != score ]]; then
    host=${WS_HOST:?missing WS_HOST}
    id=${WS_INSTANCE:?missing WS_INSTANCE}
    sshbin=${WS_SSH:?missing WS_SSH}
    [[ "$host" =~ ^[a-z0-9_]+@[a-zA-Z0-9.-]+$ && "$id" =~ ^i-[a-z0-9]+$ && -x "$sshbin" ]] || exit 2
fi
remote_exec() {
    "$sshbin" "$host" "set -eu; umask 077; test \"\$(cat /var/lib/cloud/data/instance-id)\" = '$id'; $1"
}
send_files() {
    rsync -rt --partial --progress -e "$sshbin" "$@" "$host:$remote/"
}
start_job() {
    remote_exec "cd $remote; test -d app; mkdir -p logs; name=logs/$action-\$(date +%s)-\$\$;
        nohup bash -c 'bash app/$cloud/run.sh $action; rc=\$?; echo \$rc > \"\$1.exit\"; exit \$rc' _ \"\$name\" </dev/null >\"\$name.log\" 2>&1 &
        echo \"job=\$! log=\$name.log\""
}
check_copy() {
    local phase=$1 root="$dest/$1"
    local h
    h=$("$py" "$cloud/process.py" check "$phase" "$core" "$root")
    [[ "$h" == "$(cat "$root/remote.sha256")" ]]
}
check_model() {
    local phase=$1 root="$dest/$1"
    local extra=()
    if [[ "$phase" == predict ]]; then extra=(--pred "$root/runs/predict"); fi
    nice -n 15 "$py" -B "$cloud/verify_results.py" --train "$root/runs/train" \
        ${extra[@]+"${extra[@]}"} --output "$root/local-$(date +%s)-$$.json"
}
case "$action" in
check)
    remote_exec 'cat /var/lib/cloud/data/instance-id; uname -sm; df -h .; free -h; command -v rsync; command -v flock; nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,utilization.gpu --format=csv'
    ;;
upload)
    (cd "$rel" && shasum -a 256 -c core.sha256 train.sha256 wheelhouse.sha256)
    remote_exec "test \"\$(uname -sm)\" = 'Linux x86_64'; mkdir -p $remote; cd $remote; test ! -e app"
    send_files "$rel"/{core.tar.gz,core.sha256,train.tar.gz,train.sha256,wheelhouse.sha256,wheelhouse}
    remote_exec "cd $remote; test \"\$(sha256sum core.tar.gz | cut -d ' ' -f1)\" = $core; sha256sum -c --quiet core.sha256 train.sha256 wheelhouse.sha256; mkdir app; tar -kxzf core.tar.gz -C app; tar -kxzf train.tar.gz -C app"
    ;;
install|train|resume|predict|audit-train|audit-predict) start_job ;;
status)
    remote_exec "cd $remote; bash app/$cloud/run.sh status; if test -d logs; then ls -t logs | head -6; for f in logs/*.exit; do if test -e \"\$f\"; then echo \"\$f \$(cat \"\$f\")\"; fi; done; latest=\$(ls -t logs/*.log | head -1); tail -c 850 \"\$latest\"; fi"
    ;;
receive-train|receive-predict)
    phase=${action#receive-}
    root="$dest/$phase"
    seal=$(remote_exec "cd $remote/app; test -f $phase-return.json; flock -n ../job.lock .venv/bin/python $cloud/process.py check $phase $core .")
    [[ "$seal" =~ ^[a-f0-9]{64}$ ]]
    mkdir -p "$root"
    if [[ -e "$root/remote.sha256" ]]; then
        [[ "$seal" == "$(cat "$root/remote.sha256")" ]]
    else
        printf '%s\n' "$seal" > "$root/remote.sha256"
    fi
    rsync -rt --partial --progress -e "$sshbin" "$host:$remote/app/$phase-return.json" "$root/"
    rsync -rt --partial --progress -e "$sshbin" "$host:$remote/logs" "$root/"
    if [[ "$phase" == predict && -d "$dest/train/runs/train" && ! -e "$root/runs/train" ]]; then
        check_copy train
        mkdir -p "$root/runs"
        cp -pR "$dest/train/runs/train" "$root/runs/"
    fi
    rsync -rt --partial --progress -e "$sshbin" "$host:$remote/app/runs" "$root/"
    check_copy "$phase"
    check_model "$phase"
    ;;
add-predict)
    check_copy train
    check_model train
    (cd "$rel" && shasum -a 256 -c predict.sha256)
    remote_exec "cd $remote; test ! -e app/runs/predict; test \"\$(sha256sum app/train-return.json | cut -d ' ' -f1)\" = $(cat "$dest/train/remote.sha256")"
    send_files "$rel"/{predict.tar.gz,predict.sha256}
    remote_exec "cd $remote; sha256sum -c predict.sha256"
    ;;
score)
    check_copy predict
    check_model predict
    root=$dest/predict
    if [[ ! -e "$dest/score" ]]; then
        nice -n 15 "$py" -B -m utils.experiment.volleyball_weak.runner.recognition score \
            --verification "$ws/frozen/verification.json" --training-dir "$root/runs/train" \
            --predictions "$root/runs/predict" --output "$dest/score" --authorize-score
    fi
    nice -n 15 "$py" -B "$cloud/verify_results.py" --train "$root/runs/train" --pred "$root/runs/predict" \
        --scores "$dest/score" --output "$dest/final-$(date +%s)-$$.json"
    ;;
*) exit 2 ;;
esac
