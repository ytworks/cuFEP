#!/usr/bin/env bash
# bash spikes/gamd_pilot.sh COMMIT [--only abfe/tyk2/rest2] [--run]
# Without --run, list the pilot commands. The tag must have been built from COMMIT.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ ${1:-} =~ ^[0-9a-f]{7,40}$ ]] || { echo "Expected a commit SHA" >&2; exit 2; }
commit=$(git rev-parse --verify "$1^{commit}")
image=$(docker image inspect --format '{{.Id}}' "cufep:$1")
shift
git diff --quiet "$commit" -- spikes/gamd_pilot.sh spikes/run_frozen.sh || {
  echo "The runner scripts must match $commit" >&2
  exit 2
}
# One immutable image for the batch. The script comes from Git, not the bind mount.
git show "$commit:spikes/gamd_pilot.py" | GPUS=1,2,3,4,5,6,7 IMAGE="$image" \
  spikes/run_frozen.sh python - "$commit" "$image" "$@"
