#!/usr/bin/env bash
# Use a separate git archive of this commit. Build and keep the image on the GPU machine:
# docker build --label org.opencontainers.image.revision="$commit" -f docker/Dockerfile -t cufep:"${commit:0:12}" .
# bash spikes/rbfe_accuracy.sh "$commit" [--run]
# Resume with the same image, archive and results, giving another DETACH_NAME.
set -euo pipefail
cd "$(dirname "$0")/.."
commit=${1:?full commit required}
[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || exit 2
shift
image=$(docker image inspect --format '{{.Id}}' "cufep:${commit:0:12}")
[[ $(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$image") == "$commit" ]]
if [[ ${1:-} == --run ]]; then
  export DETACH_NAME=${DETACH_NAME:-rbfe45-${commit:0:12}}
fi
GPUS=0,1,2,3,4,5,6,7 IMAGE="$image" spikes/run_frozen.sh python spikes/rbfe_accuracy.py "$commit" "$image" "$@"
