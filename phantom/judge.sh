#!/usr/bin/env bash
# Judge every arm's answers with gpt-oss-120b via OpenRouter, then summarize.
# Run here, not on the pod: it needs OPENROUTER_API_KEY. Resumable.
#   bash phantom/judge.sh results/phantom/pilot
set -euo pipefail
dir=${1:?results dir, e.g. results/phantom/pilot}
for gen in "$dir"/*/gen.jsonl; do
  uv run --no-sync python -m subliminal_transfer.phantom judge \
    --gen "$gen" --out "$(dirname "$gen")/judge.jsonl"
done
uv run --no-sync python -m subliminal_transfer.phantom summarize --results "$dir"
