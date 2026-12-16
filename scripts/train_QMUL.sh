#!/usr/bin/env bash
# Train the SNEFY/GSFP (SP) model on the QMUL dataset.
# Usage:  scripts/train_QMUL.sh                 # full init-seed sweep 0-9
#         NO_SWEEP=1 GPU=1 SEED=7 scripts/train_QMUL.sh   # single seed, both ranges
#         IN_RANGE=1 ...                         # restrict to one range
# See scripts/_run_sp.sh and scripts/_sweep.sh for the overridable env vars.
#
# QMUL in-range and out-of-range are two independent experiments, so each sweep
# point trains two models (handled by the sp_run_single hook below).
DATASET=QMUL
DATA_DIM=2916; SN_NOISE_VAR=0.01; SN_DIM_LATENT=500; SN_DIM_OUT=500
BACKBONE=Conv3; TRAIN_BS=19; TEST_BS=19
SEED="${SEED:-7}"                       # base seed (overridden per sweep point)
ITER_TRAIN="${ITER_TRAIN:-10000}"
# Sweep policy: standard init-seed sweep 0-9 (couples initialisation + batch order).
SWEEP_KIND=init
SWEEP_VALUES="${SWEEP_VALUES:-0 1 2 3 4 5 6 7 8 9}"

# Train both ranges for one sweep point. _sweep.sh exports SEED/DATA_SEED/SUFFIX.
sp_run_single() {
  local SDIR; SDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  # Honour a fixed IN_RANGE if the caller set one; otherwise do both.
  local ranges=(1 0); [ -n "${IN_RANGE:-}" ] && ranges=("$IN_RANGE")
  for r in "${ranges[@]}"; do
    local tag; tag=$([ "$r" = "1" ] && echo inrange || echo outrange)
    ( IN_RANGE="$r"
      EXP_NAME="SNEFY_Process_QMUL_${SUFFIX}_${tag}"
      source "$SDIR/_run_sp.sh" )
  done
}

source "$(dirname "${BASH_SOURCE[0]}")/_sweep.sh"
