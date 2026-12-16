#!/usr/bin/env bash
# Train the SNEFY/GSFP (SP) model on the `mixed_noise_sines` dataset.
# Usage:  scripts/train_mixed_noise_sines.sh   |   GPU=1 SEED=7 scripts/train_mixed_noise_sines.sh
# See scripts/_run_sp.sh for the full list of overridable env vars.
DATASET=mixed_noise_sines
DATA_DIM=40; SN_NOISE_VAR=0.1; SN_DIM_LATENT=10; SN_DIM_OUT=10
BACKBONE=MLP2; TRAIN_BS=10; TEST_BS=200
SEED="${SEED:-7}"                       # base seed (overridden per sweep point)
ITER_TRAIN="${ITER_TRAIN:-10000}"
# Sweep policy: standard init-seed sweep 0-9 (couples initialisation + batch order).
SWEEP_KIND=init
SWEEP_VALUES="${SWEEP_VALUES:-0 1 2 3 4 5 6 7 8 9}"
source "$(dirname "${BASH_SOURCE[0]}")/_sweep.sh"
