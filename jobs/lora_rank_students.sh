#!/usr/bin/env bash
# Students with their adapters kept, for scripts/lora_rank.py. Same published
# data and settings as mx-divergence seed 0; micro-batch 4 only so it fits the
# 8 GB local card (gradient accumulation keeps the batch at 16).
set -euxo pipefail
for c in full mask_top mask_rand; do
  uv run --no-sync python -m subliminal_transfer.train --stage student \
    --run-dir runs/lora-rank --restore-from-hf --restore-run-name elephant-digits \
    --conditions "$c" --seeds 0 --micro-batch-size 4 --save-adapter --no-wandb
done
