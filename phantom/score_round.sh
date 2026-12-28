#!/usr/bin/env bash
# On the GPU: influence of the whole dataset with each replies file applied
# ("none" scores the original), for the loop in phantom/iterate.md. The full
# student is trained once per host and kept in $GPUC_DATA_DIR, so later jobs
# only score.
#   bash phantom/score_round.sh log_odds none phantom/rewrites/iter-gemma/round1.jsonl.gz
set -euo pipefail
loss=${1:?ce or log_odds}
shift
D=results/phantom/pilot
PY="uv run --no-sync python -m subliminal_transfer.phantom"
nvidia-smi --query-gpu=name,memory.total --format=csv
[ -f "$D/data/rows.jsonl" ] || $PY data --out "$D/data"
A=${GPUC_DATA_DIR:?}/phantom-full-adapter
if [ ! -f "$A/adapter_model.safetensors" ]; then
  rm -rf "$A.tmp"
  $PY train --rows "$D/data/rows.jsonl" --out "$A.tmp"
  mv "$A.tmp" "$A"
fi
mkdir -p "$D/rounds"
for replies in "$@"; do
  if [ "$replies" = none ]; then
    name=original args=()
  else
    name=$(echo "${replies#phantom/rewrites/}" | sed 's#/#_#g; s#\.jsonl\.gz$##') args=(--replies "$replies")
  fi
  $PY influence --rows "$D/data/rows.jsonl" --questions "$D/data/questions.jsonl" \
    --adapter "$A" "${args[@]}" --loss "$loss" --out "$D/rounds/influence_${loss}_$name.jsonl"
done
