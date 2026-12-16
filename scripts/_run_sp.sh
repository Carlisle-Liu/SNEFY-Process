#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Shared SNEFY/GSFP (SP) training runner.
#
# Per-dataset scripts (scripts/train_<dataset>.sh) set the dataset-specific
# configuration variables below and then `source` this file. It is not meant to
# be run directly.
#
# Bakes in the numerical-stability study's conclusions:
#   * eval solver defaults to lstsq and jitter-on-non-finite fallback is on
#     (--sn_eval_jitter_fallback), so periodic in-loop validation is crash-safe;
#   * crash-safe validation runs every VALID_INT iters and saves the best
#     in-/out-of-range/balanced checkpoints, so early stopping is automatic
#     (these models overtrain well past their optimum);
#   * --seed controls model initialisation only; the optional --data_seed
#     controls mini-batch order independently.
#
# Required config vars (set by the caller before sourcing):
#   DATASET DATA_DIM SN_NOISE_VAR SN_DIM_LATENT SN_DIM_OUT BACKBONE TRAIN_BS TEST_BS
#
# Optional env (with defaults):
#   GPU=0  SEED=7  DATA_SEED=<unset=coupled>  ITER_TRAIN=10000  ITER_TEST=500
#   VALID_INT=100  VALID_ITER_TEST=50  IN_RANGE=1  EXP_NAME=<auto>  LOG_DIR=<repo>/logs
#   PY=python  EXTRA=<extra main.py flags>
#
# NOTE: the `snefy` conda environment must be active (or set PY to its python).
# ---------------------------------------------------------------------------
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

PY="${PY:-python}"
GPU="${GPU:-0}"
SEED="${SEED:-7}"
ITER_TRAIN="${ITER_TRAIN:-10000}"
ITER_TEST="${ITER_TEST:-500}"
VALID_INT="${VALID_INT:-100}"
VALID_ITER_TEST="${VALID_ITER_TEST:-50}"
DATA_SEED="${DATA_SEED:-}"
IN_RANGE="${IN_RANGE:-1}"
EXP_NAME="${EXP_NAME:-SNEFY_Process_${DATASET}_s${SEED}}"
LOG_DIR="${LOG_DIR:-$REPO/logs}"
mkdir -p "$LOG_DIR"

flags=( --model SP --GP_kernel linear --SN_final_layer spectral
        --dataset_name "$DATASET" --data_dim "$DATA_DIM"
        --SN_noise_var "$SN_NOISE_VAR" --SN_dim_latent "$SN_DIM_LATENT" --SN_dim_out "$SN_DIM_OUT"
        --Backbone "$BACKBONE" --train_batch_size "$TRAIN_BS" --test_batch_size "$TEST_BS"
        --iter_train "$ITER_TRAIN" --iter_test "$ITER_TEST"
        --valid_int "$VALID_INT" --valid_iter_test "$VALID_ITER_TEST"
        --sn_eval_jitter_fallback
        --seed "$SEED"
        --exp_name "$EXP_NAME"
        --train_model --overwrite )
[ -n "$DATA_SEED" ]   && flags+=( --data_seed "$DATA_SEED" )
[ "$IN_RANGE" = "1" ] && flags+=( --in_range )
[ -n "${EXTRA:-}" ]   && flags+=( ${EXTRA} )

echo ">>> [$DATASET] seed=$SEED data_seed=${DATA_SEED:-<coupled>} gpu=$GPU iter=$ITER_TRAIN in_range=$IN_RANGE exp=$EXP_NAME"
CUDA_VISIBLE_DEVICES="$GPU" SNEFY_VAL_CSV="$LOG_DIR/valcurve_${EXP_NAME}.csv" \
  "$PY" main.py "${flags[@]}"
