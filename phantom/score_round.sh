#!/usr/bin/env bash
# On the GPU: influence of the whole dataset with one editing round's replies
# applied, for the loop in phantom/iterate.md. The full student is trained once per
# host and kept in $GPUC_DATA_DIR, so later rounds only score.
#   bash phantom/score_round.sh phantom/rewrites/iter/round1.jsonl.gz
set -euo pipefail
replies=${1:?replies file}
name=$(basename "$replies" .jsonl.gz)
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
$PY influence --rows "$D/data/rows.jsonl" --questions "$D/data/questions.jsonl" \
  --adapter "$A" --replies "$replies" --out "$D/rounds/influence_$name.jsonl"
