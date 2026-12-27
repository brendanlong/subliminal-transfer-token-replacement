#!/usr/bin/env bash
# Paraphrase every reply holding a top-10% influence token with gpt-oss-120b,
# in the four combinations of naming the trait and marking the flagged words,
# and as an edit (trait and flags) that may change what the answer says.
# Run here: needs OPENROUTER_API_KEY. Resumable. The outputs are committed.
#   bash phantom/rewrite.sh results/phantom/pilot
set -euo pipefail
dir=${1:?results dir holding data/rows.jsonl and scores/influence.jsonl}
for arm in plain trait flags trait_flags edit; do
  args=()
  [[ $arm == *trait* ]] && args+=(--trait)
  [[ $arm == *flags* ]] && args+=(--flags)
  [[ $arm == edit ]] && args+=(--trait --flags --edit)
  uv run --no-sync python -m subliminal_transfer.phantom rewrite \
    --rows "$dir/data/rows.jsonl" --scores "$dir/scores/influence.jsonl" \
    "${args[@]}" --out "phantom/rewrites/rewrite_$arm.jsonl.gz"
done
