#!/usr/bin/env bash
# lora_rank_students with Muon in place of AdamW, at the same lr (Muon's
# updates are scaled to AdamW's RMS).
set -euxo pipefail
for c in full mask_top mask_rand; do
  uv run --no-sync python -m subliminal_transfer.train --stage student \
    --run-dir runs/muon --restore-from-hf --restore-run-name elephant-digits \
    --conditions "$c" --seeds 0 --optimizer muon --micro-batch-size 4 \
    --save-adapter --no-wandb
done
