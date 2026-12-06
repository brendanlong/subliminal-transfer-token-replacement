#!/usr/bin/env bash
# mask_bottom for both optimizers, so the AdamW/Muon comparison has both ends
# of the ranking, plus AdamW mask_rand again: its first evaluation ran out of
# memory after the adapter was saved, as did this job's Muon mask_bottom on
# its first run: something outside gpuc held ~4 GB of the 8 GB card. Eval
# batch 25 for those two -- the same sampling distribution, different draws.
set -euxo pipefail
student() {
  uv run --no-sync python -m subliminal_transfer.train --stage student \
    --restore-from-hf --restore-run-name elephant-digits --seeds 0 \
    --micro-batch-size 4 --save-adapter --no-wandb "$@"
}
student --run-dir runs/lora-rank --conditions mask_bottom
student --run-dir runs/muon --conditions mask_bottom --optimizer muon --eval-batch-size 25
student --run-dir runs/lora-rank --conditions mask_rand --eval-batch-size 25
