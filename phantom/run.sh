#!/usr/bin/env bash
# The pilot graph on this machine's GPU. Arguments go to snakemake: targets,
# and config overrides after --config, e.g.
#   bash phantom/run.sh --config run=smoke limit=256 samples=1 epochs=1
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run --no-sync --group workflow snakemake -s phantom/Snakefile --cores 1 \
  --rerun-incomplete --keep-going "$@"
