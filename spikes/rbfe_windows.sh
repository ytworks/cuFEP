#!/usr/bin/env bash
# Print the queue by default. --run validates the first eight new results before the remaining 78.
set -euo pipefail
cd "$(dirname "$0")/.."
image=$(docker image inspect --format '{{.Id}}' cufep:3c78d37f317e)
GPUS=0,1,2,3,4,5,6,7 IMAGE="$image" spikes/run_frozen.sh python spikes/rbfe_windows.py "$image" "$@"
