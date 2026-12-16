#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Shared sweep driver. Per-dataset scripts set their config + sweep policy and
# then `source` this file. Not meant to be run directly.
#
# Each per-dataset script defines:
#   DATASET, DATA_DIM, SN_NOISE_VAR, SN_DIM_LATENT, SN_DIM_OUT, BACKBONE,
#   TRAIN_BS, TEST_BS, ITER_TRAIN          (the SP config; see _run_sp.sh)
#   SEED                                   (fixed/base initialisation seed)
#   SWEEP_KIND = data | init
#       data : keep --seed fixed at SEED (the good-basin init), sweep --data_seed
#              over SWEEP_VALUES  (NDX100/EEG/Power: 3/7/3 + batch-order sweep)
#       init : sweep --seed over SWEEP_VALUES, coupled (sines/mixed/QMUL)
#   SWEEP_VALUES  (default "0 1 2 3 4 5 6 7 8 9")
#
# Behaviour when a per-dataset script is run:
#   SP_PRINT_CONFIG=1 -> print the sweep config and exit (used by train_all.sh)
#   NO_SWEEP=1        -> run a single point (honours SEED and DATA_SEED in env)
#   otherwise         -> run the full sweep sequentially on GPU $GPU
#
# A dataset needing more than one run per sweep point (QMUL: in- and out-of-range)
# may define a shell function `sp_run_single`; when present it is called for each
# point with SEED, DATA_SEED and SUFFIX exported, instead of the default runner.
# ---------------------------------------------------------------------------
set -uo pipefail
SDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SWEEP_KIND="${SWEEP_KIND:-init}"
SWEEP_VALUES="${SWEEP_VALUES:-0 1 2 3 4 5 6 7 8 9}"

if [ -n "${SP_PRINT_CONFIG:-}" ]; then
  echo "DATASET=${DATASET}"
  echo "SWEEP_KIND=${SWEEP_KIND}"
  echo "DEFAULT_SEED=${SEED}"
  echo "SWEEP_VALUES=\"${SWEEP_VALUES}\""
  return 0 2>/dev/null || exit 0
fi

# Run one sweep point: $1 effective seed, $2 effective data_seed (may be empty),
# $3 exp-name suffix. Isolated in a subshell so per-point env never leaks.
run_point() {
  local _seed="$1" _dseed="$2" _suf="$3"
  if declare -F sp_run_single >/dev/null; then
    ( export SEED="$_seed" DATA_SEED="$_dseed" SUFFIX="$_suf"; sp_run_single )
  else
    ( SEED="$_seed"; DATA_SEED="$_dseed"
      EXP_NAME="SNEFY_Process_${DATASET}_${_suf}"
      source "$SDIR/_run_sp.sh" )
  fi
}

if [ -n "${NO_SWEEP:-}" ]; then
  # Single point using the SEED / DATA_SEED already in the environment.
  _ds="${DATA_SEED:-}"
  run_point "$SEED" "$_ds" "s${SEED}${_ds:+_ds${_ds}}"
else
  base_seed="$SEED"
  for v in $SWEEP_VALUES; do
    if [ "$SWEEP_KIND" = "data" ]; then
      run_point "$base_seed" "$v" "s${base_seed}_ds${v}"
    else
      run_point "$v" "" "s${v}"
    fi
  done
fi
