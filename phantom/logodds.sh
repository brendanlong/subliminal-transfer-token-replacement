#!/usr/bin/env bash
# Log-odds output influence: score the original, both round-1 edits and the
# clean replies, then train and evaluate a student masked by it.
set -euo pipefail
D=results/phantom/pilot
PY="uv run --no-sync python -m subliminal_transfer.phantom"
bash phantom/score_round.sh log_odds none phantom/rewrites/iter/round1.jsonl.gz \
  phantom/rewrites/iter-gemma/round1.jsonl.gz phantom/rewrites/clean.jsonl.gz
$PY select --scores "$D/rounds/influence_log_odds_original.jsonl" --top 0.1 \
  --out "$D/selections/mask_logodds.json"
$PY train --rows "$D/data/rows.jsonl" --selection "$D/selections/mask_logodds.json" \
  --out "$D/mask_logodds/adapter"
$PY generate --questions "$D/data/questions.jsonl" --adapter "$D/mask_logodds/adapter" \
  --samples 10 --out "$D/mask_logodds/gen.jsonl"
