#!/usr/bin/env bash
# Assumes an activated environment and NC_WEIGHTS pointing to pinned checkpoints.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p cache
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TABPFN_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1
panel=${1:-dev}
workers=${2:-1}
pids=()
for ((i=0; i<workers; i++)); do
  export TABPFN_MODEL_CACHE_SIZE=1
  python -u fast.py --panel "$panel" --shard "$i" --shards "$workers" > "cache/$panel-$i.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
