#!/usr/bin/env bash
# Train the SNEFY/GSFP (SP) model on the Power dataset.
# Usage:  scripts/train_Power.sh   |   GPU=1 SEED=3 DATA_SEED=0 scripts/train_Power.sh
# See scripts/_run_sp.sh for the full list of overridable env vars.
#
# SEED default 3 is the recommended good-basin initialisation found in the
# numerical-stability study (best-balanced NLL ~ -1.1 near iter 6-7k).
DATASET=Power
DATA_DIM=5; SN_NOISE_VAR=0.0001; SN_DIM_LATENT=2; SN_DIM_OUT=1
BACKBONE=MLP2; TRAIN_BS=10; TEST_BS=200
SEED="${SEED:-3}"                       # fixed good-basin initialisation
ITER_TRAIN="${ITER_TRAIN:-12000}"
# Sweep policy: keep the good init fixed, sweep the batch-order (--data_seed) 0-9.
SWEEP_KIND=data
SWEEP_VALUES="${SWEEP_VALUES:-0 1 2 3 4 5 6 7 8 9}"
source "$(dirname "${BASH_SOURCE[0]}")/_sweep.sh"
