#!/usr/bin/env bash
# 本机前台单次执行，跟随指定训练任务直到评分，不创建实例或后台定时任务。
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export TZ=Asia/Shanghai
cloud=experiments/volleyball-weak/cloud
base=experiments/volleyball-weak/workdir/ws41-a10-v1
core=$(awk '{print $1}' "$base/release/core.sha256")
[[ "$core" =~ ^[a-f0-9]{64}$ && "$WS_INSTANCE" =~ ^i-[a-z0-9]+$ ]] || exit 1
remote=atsr-ws41-$core
dest=$base/returns/$core
mkdir -p "$dest"
mkdir "$dest/.following"
trap 'rmdir "$dest/.following"' EXIT
dir=$(mktemp -d "$dest/follow-XXXXXX")
echo "$dir"
echo "$$" > "$dir/pid"
step() {
    local name=$1
    date +%Y-%m-%dT%H:%M:%S%z
    echo "$name"
    bash "$cloud/transfer.sh" "$name" > "$dir/$name.log" 2>&1 || {
        tail -c 850 "$dir/$name.log"; return 1
    }
    tail -c 600 "$dir/$name.log"
}
follow() {
    local name=$1 log state
    log=$(sed -n 's/^job=[0-9]* log=logs\/\([a-z]*-[0-9]*-[0-9]*\)\.log$/\1/p' "$2")
    [[ "$log" =~ ^(train|resume|predict)-[0-9]+-[0-9]+$ && "$log" == "$name"-* ]] || exit 1
    local failed=0 deadline=$((SECONDS+86400))
    while (( SECONDS < deadline )); do
        if state=$("$WS_SSH" "$WS_HOST" "set -eu; test \"\$(cat /var/lib/cloud/data/instance-id)\" = '$WS_INSTANCE'; cd $remote; test -f logs/$log.log; if test -f logs/$log.exit; then cat logs/$log.exit; elif flock -n job.lock true; then echo unlocked; else echo running; fi"); then
            failed=0
            case "$state" in
                0) echo "$name completed $(date +%Y-%m-%dT%H:%M:%S%z)";return 0 ;;
                running) ;;
                unlocked) sleep 4; bash "$cloud/transfer.sh" status; return 1 ;;
                2) if [[ "$name" == predict ]]; then echo 'Manual review required';step receive-predict; fi; return 1 ;;
                *) echo "$name exit=$state";bash "$cloud/transfer.sh" status;return 1 ;;
            esac
        else
            failed=$((failed+1))
            if (( failed >= 10 )); then echo 'SSH unavailable'; return 1; fi
        fi
        sleep 90
    done
    echo "Monitor timed out"; return 1
}
follow train "${1:?path to training startup receipt}"
step receive-train
step add-predict
step predict
sleep 6
follow predict "$dir/predict.log"
step receive-predict
step score
echo "WS-41 complete $(date +%Y-%m-%dT%H:%M:%S%z)"
