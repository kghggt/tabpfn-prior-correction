#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
sha256sum -c design.sha256
sha256sum -c interval.sha256
mkdir -p cache
workers=${1:-1}
pids=()
for ((i=0;i<workers;i++)); do
    python -u follow.py --shard "$i" --shards "$workers" >"cache/follow-$i.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
