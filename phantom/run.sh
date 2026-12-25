#!/usr/bin/env bash
# The pilot graph on this machine's GPU. Arguments are snakemake --config
# overrides, e.g. `bash phantom/run.sh run=smoke limit=256 samples=1 epochs=1`.
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run --no-sync --group workflow snakemake -s phantom/Snakefile --cores 1 \
  --rerun-incomplete --keep-going --config run=pilot "$@"
