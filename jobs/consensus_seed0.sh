#!/usr/bin/env bash
# Seed 0 of config 'consensus' on a rented card, plus the 1B models' dose-matched
# random arm as a cheap check that this machine reproduces the published controls.
# Its inputs, the corpus and the consensus rankings (built on a CPU with the
# consensus_ranking rule), must already be in $GPUC_DATA_DIR/consensus-inputs
# with the results tree's layout. Trains two students at once.
set -euo pipefail
R=results-consensus
mkdir -p "$R"
cp -r "$GPUC_DATA_DIR/consensus-inputs/." "$R/"
targets=()
for m in llama llama8b olmo olmo3; do
  for end in top bottom; do
    targets+=("$R/$m/students/consensus/mask_$end/d27/seed0/result.json")
  done
done
for m in llama olmo; do
  targets+=("$R/$m/students/shared/mask_rand/d27/seed0/result.json")
done
uv run --no-sync --group workflow snakemake "${targets[@]}" --cores 2 --resources gpu=2 \
  --allowed-rules ranked_student shared_random --keep-going --config results=$R
