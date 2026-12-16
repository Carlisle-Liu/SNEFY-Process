#!/usr/bin/env bash
# Train the SNEFY/GSFP (SP) model on the NDX100 dataset.
# Usage:  scripts/train_NDX100.sh   |   GPU=1 SEED=3 DATA_SEED=0 scripts/train_NDX100.sh
# See scripts/_run_sp.sh for the full list of overridable env vars.
#
# SEED default 3 is the recommended good-basin initialisation found in the
# numerical-stability study (best-balanced NLL ~ -3.4 near iter 11k). Performance
# is init-sensitive; batch order (DATA_SEED) adds secondary variance on NDX100.
DATASET=NDX100
DATA_DIM=5; SN_NOISE_VAR=0.0001; SN_DIM_LATENT=2; SN_DIM_OUT=1
BACKBONE=MLP2; TRAIN_BS=10; TEST_BS=200
SEED="${SEED:-3}"                       # fixed good-basin initialisation
ITER_TRAIN="${ITER_TRAIN:-15000}"
# Sweep policy: keep the good init fixed, sweep the batch-order (--data_seed) 0-9.
SWEEP_KIND=data
SWEEP_VALUES="${SWEEP_VALUES:-0 1 2 3 4 5 6 7 8 9}"
source "$(dirname "${BASH_SOURCE[0]}")/_sweep.sh"
