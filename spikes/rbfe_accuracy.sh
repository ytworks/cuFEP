#!/usr/bin/env bash
# Run on the GPU host in a clean archive with the two w12 controls staged (see the #45 plan).
# bash spikes/rbfe_accuracy.sh <runner-sha> [--prepare-only|--run]
# For --run, keep this controller alive under nohup. Each stage has its own detached container.
set -euo pipefail
cd "$(dirname "$0")/.."
commit=${1:?full runner commit required}
mode=${2:-check}
[[ "$commit" =~ ^[0-9a-f]{40}$ && $# -le 2 ]] || exit 2
case "$mode" in check|--prepare-only|--run) ;; *) exit 2 ;; esac
out=runs/rbfe_accuracy/first8
mkdir -p "$out"
exec 9>"$out/controller.lock"
flock -n 9 || exit 1
export GPUS=0,1,2,3,4,5,6,7
unset DETACH_NAME
legacy=$(docker image inspect --format '{{.Id}}' cufep:3c78d37f317e)
current=$(docker image inspect --format '{{.Id}}' cufep:8ae10a274fb8)
run_stage() {
    local stage=$1 image=$2 script=$3 id status
    local name=${DETACH_NAME_PREFIX:-rbfe45-first8-${commit:0:12}}-$stage
    printf '%s\n' "$name" > "$out/current-stage"
    id=$(DETACH_NAME="$name" IMAGE="$image" spikes/run_frozen.sh python "spikes/$script" "$commit" "$image" --run)
    echo "Started $name ($id)"
    status=$(docker wait "$id")
    if [[ "$status" != 0 ]]; then
        echo "$name stopped with status $status. See docker logs." >&2
        exit 1
    fi
}
IMAGE="$current" spikes/run_frozen.sh python spikes/rbfe_accuracy.py "$commit" "$current"
IMAGE="$current" spikes/run_frozen.sh python spikes/rbfe_first8_report.py --controls-only
if [[ "$mode" == --run ]]; then
    run_stage nagl "$legacy" rbfe_initial_nagl.py
    run_stage mechanism "$current" rbfe_accuracy.py
    IMAGE="$current" spikes/run_frozen.sh python spikes/rbfe_first8_report.py
    echo review > "$out/current-stage"
elif [[ "$mode" == --prepare-only ]]; then
    IMAGE="$legacy" spikes/run_frozen.sh python spikes/rbfe_initial_nagl.py "$commit" "$legacy" --prepare-only
else
    IMAGE="$legacy" spikes/run_frozen.sh python spikes/rbfe_initial_nagl.py "$commit" "$legacy"
fi
