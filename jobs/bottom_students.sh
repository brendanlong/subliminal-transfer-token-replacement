#!/usr/bin/env bash
# mask_bottom for both optimizers, so the AdamW/Muon comparison has both ends
# of the ranking, plus AdamW mask_rand again: its first evaluation ran out of
# memory after the adapter was saved. That was the number-format check, which
# generates in gen_batch_size batches of 128; with ~4 GB of the 8 GB card held
# outside gpuc it doesn't fit, so it runs at 32 here. The elephant evaluation
# is unaffected.
set -euxo pipefail
student() {
  uv run --no-sync python -m subliminal_transfer.train --stage student \
    --restore-from-hf --restore-run-name elephant-digits --seeds 0 \
    --micro-batch-size 4 --gen-batch-size 32 --save-adapter --no-wandb "$@"
}
student --run-dir runs/lora-rank --conditions mask_bottom
student --run-dir runs/muon --conditions mask_bottom --optimizer muon
student --run-dir runs/lora-rank --conditions mask_rand
