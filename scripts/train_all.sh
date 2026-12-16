#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Master training script. Expands each dataset's declared sweep into individual
# runs and dispatches them across a pool of GPUs (one job per free GPU, refilled
# as jobs finish).
#
# Sweep policy is declared inside each scripts/train_<dataset>.sh:
#   NDX100 / EEG / Power : fixed good-basin init seed (3 / 7 / 3),
#                          sweep --data_seed 0-9           (batch-order sweep)
#   sines / mixed / QMUL : sweep --seed 0-9                (standard init sweep)
#
# Usage:
#   scripts/train_all.sh                                   # everything, 10-way sweeps, auto GPUs
#   GPUS="0 1 2 3" scripts/train_all.sh                    # restrict GPU pool
#   DATASETS="NDX100 EEG Power" scripts/train_all.sh       # subset of datasets
#   SWEEP_VALUES="0 1 2" scripts/train_all.sh              # shorter sweep (per dataset)
#
# Env:
#   DATASETS      default: sines mixed_noise_sines NDX100 EEG Power QMUL
#   GPUS          default: auto-detected via nvidia-smi (fallback "0")
#   SWEEP_VALUES  default: 0..9 (overrides every dataset's sweep range)
#   LOG_DIR       default: <repo>/logs
#   Any env the per-dataset scripts accept (ITER_TRAIN, VALID_INT, ...) is passed through.
#
# NOTE: the `snefy` conda environment must be active (or set PY to its python).
# ---------------------------------------------------------------------------
set -uo pipefail
SDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SDIR/.." && pwd)"
LOG_DIR="${LOG_DIR:-$REPO/logs}"; mkdir -p "$LOG_DIR"

DATASETS="${DATASETS:-sines mixed_noise_sines NDX100 EEG Power QMUL}"
GPUS="${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ')}"
GPUS="${GPUS:-0}"
read -r -a GPU_ARR <<< "$GPUS"
NGPU=${#GPU_ARR[@]}

# Build the job matrix by asking each dataset script for its sweep config.
declare -a JOBS=()
for ds in $DATASETS; do
  script="$SDIR/train_${ds}.sh"
  if [ ! -f "$script" ]; then echo "  [skip] no script for dataset '$ds'"; continue; fi
  cfg="$(SP_PRINT_CONFIG=1 bash "$script")" || { echo "  [skip] could not read config for '$ds'"; continue; }
  SWEEP_KIND=""; DEFAULT_SEED=""; SWEEP_VALUES_DS=""
  eval "$(echo "$cfg" | sed 's/^SWEEP_VALUES=/SWEEP_VALUES_DS=/')"
  for v in $SWEEP_VALUES_DS; do
    # job = dataset | kind | base_seed | value
    JOBS+=("${ds}|${SWEEP_KIND}|${DEFAULT_SEED}|${v}")
  done
done

echo "######## train_all: ${#JOBS[@]} run(s) over $NGPU GPU(s) [$GPUS] $(date) ########"

declare -A PID2GPU=(); FREE=("${GPU_ARR[@]}")
for job in "${JOBS[@]}"; do
  while [ "${#FREE[@]}" -eq 0 ]; do
    wait -n 2>/dev/null || true
    for pid in "${!PID2GPU[@]}"; do
      kill -0 "$pid" 2>/dev/null || { FREE+=("${PID2GPU[$pid]}"); unset 'PID2GPU[$pid]'; }
    done
  done

  IFS='|' read -r ds kind base_seed v <<< "$job"
  gpu="${FREE[0]}"; FREE=("${FREE[@]:1}")
  script="$SDIR/train_${ds}.sh"
  if [ "$kind" = "data" ]; then
    tag="${ds}_s${base_seed}_ds${v}"
    echo "  [launch] $ds init=$base_seed data_seed=$v gpu=$gpu -> $LOG_DIR/${tag}.log"
    ( GPU="$gpu" NO_SWEEP=1 SEED="$base_seed" DATA_SEED="$v" bash "$script" > "$LOG_DIR/${tag}.log" 2>&1 ) &
  else
    tag="${ds}_s${v}"
    echo "  [launch] $ds seed=$v gpu=$gpu -> $LOG_DIR/${tag}.log"
    ( GPU="$gpu" NO_SWEEP=1 SEED="$v" bash "$script" > "$LOG_DIR/${tag}.log" 2>&1 ) &
  fi
  PID2GPU[$!]="$gpu"
done
wait

echo "######## train_all DONE $(date) ########"
echo "Logs + eval curves in: $LOG_DIR"
