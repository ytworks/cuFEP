#!/usr/bin/env bash
# bash spikes/gamd_full.sh [--run] [--only rbfe/tyk2/rest2]
set -euo pipefail
cd "$(dirname "$0")/.."
commit=3c78d37f317e22e89eed4fb65b148709c284e43c
image=$(docker image inspect --format '{{.Id}}' "cufep:${commit:0:12}")
GPUS=0,1,2,3,4,5,6,7 IMAGE="$image" spikes/run_frozen.sh python spikes/gamd_full.py "$commit" "$image" "$@"
