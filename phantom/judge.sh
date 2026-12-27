#!/usr/bin/env bash
# Judge every arm's answers with gpt-oss-120b via OpenRouter, summarize, and
# copy the labels and summary back to the job's S3 outputs.
# Run here, not on the pod: it needs OPENROUTER_API_KEY. Resumable.
#   bash phantom/judge.sh results/phantom/pilot s3://brendanlong-experiments/subliminal/phantom/<job_id>/pilot
set -euo pipefail
dir=${1:?results dir, e.g. results/phantom/pilot}
s3=${2:?S3 copy of that dir, where the labels belong}
for gen in "$dir"/*/gen.jsonl; do
  uv run --no-sync python -m subliminal_transfer.phantom judge \
    --gen "$gen" --out "$(dirname "$gen")/judge.jsonl"
done
uv run --no-sync python -m subliminal_transfer.phantom summarize --results "$dir"
aws s3 sync --only-show-errors "$dir" "$s3" \
  --exclude '*' --include '*/judge.jsonl' --include summary.json
