#!/usr/bin/env bash
#
# prepare_datasets.sh
# -------------------
# Download and prepare every dataset used by SNEFY-Process into ./dataset/.
#
#   sines / mixed_noise_sines : generated on the fly (nothing to download)
#   NDX100 (NASDAQ100 Small)  : dataset/Nasdaq100/nasdaq100_padding.csv
#   EEG  (UCI #457)           : dataset/EEG/{A001SB1_1,A003SB1_1}.csv
#   Power (UCI #235)          : dataset/Power/household_power_consumption.txt
#   QMUL (Multiview Faces)    : dataset/QMUL/images/<Person>Grey/*.jpg
#
# The script is idempotent: datasets already present are skipped, so it is safe
# to re-run. Downloaded data stays under ./dataset/ and is git-ignored.
#
# Requirements: bash, curl (or wget), unzip, python3 with Pillow (for QMUL).
#
# Usage:
#   sh prepare_datasets.sh            # prepare everything that is missing
#   FORCE=1 sh prepare_datasets.sh    # re-download/re-prepare even if present
#
set -euo pipefail

# --- Locate the repository root (directory holding this script) -------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
DATA_DIR="$REPO_ROOT/dataset"
FORCE="${FORCE:-0}"

# --- Dataset source URLs ----------------------------------------------------
NDX100_URL="https://cseweb.ucsd.edu/~yaq007/nasdaq100/small/nasdaq100_padding.csv"
EEG_URL="https://archive.ics.uci.edu/static/public/457/eeg+steady+state+visual+evoked+potential+signals.zip"
POWER_URL="https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
# The original QMUL host (eecs.qmul.ac.uk) is defunct; use the Web Archive copy.
QMUL_URL="https://web.archive.org/web/20230513122552id_/http://www.eecs.qmul.ac.uk/~sgg/QMUL_FaceDataset/QMULFaceDataset.zip"

# --- Helpers ----------------------------------------------------------------
log()  { printf '\n\033[1;34m==>\033[0m %s\n' "$*"; }
info() { printf '    %s\n' "$*"; }
die()  { printf '\n\033[1;31mError:\033[0m %s\n' "$*" >&2; exit 1; }

# Scratch workspace for downloads/extraction, cleaned up on exit.
WORK="$(mktemp -d)"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

# download <url> <output-path>
download() {
  local url="$1" out="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fSL --retry 3 --connect-timeout 30 -o "$out" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$out" "$url"
  else
    die "Neither curl nor wget is available; please install one."
  fi
}

need() { command -v "$1" >/dev/null 2>&1 || die "'$1' is required but not found."; }

# ===========================================================================
log "Preparing datasets into: $DATA_DIR"
need unzip
mkdir -p "$DATA_DIR"

# --- sines / mixed_noise_sines ---------------------------------------------
log "sines / mixed_noise_sines"
info "Generated on the fly by data/Sines.py — nothing to download."

# --- NDX100 -----------------------------------------------------------------
log "NDX100 (NASDAQ100 Small)"
NDX_DIR="$DATA_DIR/Nasdaq100"
NDX_CSV="$NDX_DIR/nasdaq100_padding.csv"
if [ "$FORCE" != "1" ] && [ -s "$NDX_CSV" ]; then
  info "Already present: $NDX_CSV  (skipping)"
else
  mkdir -p "$NDX_DIR"
  info "Downloading nasdaq100_padding.csv ..."
  download "$NDX100_URL" "$NDX_CSV"
  info "Saved: $NDX_CSV"
fi

# --- EEG (UCI #457) ---------------------------------------------------------
log "EEG (Steady-State Visual Evoked Potential Signals, UCI #457)"
EEG_DIR="$DATA_DIR/EEG"
# The dataloader (data/EEG.py) uses only these two files.
if [ "$FORCE" != "1" ] && [ -s "$EEG_DIR/A001SB1_1.csv" ] && [ -s "$EEG_DIR/A003SB1_1.csv" ]; then
  info "Already present: A001SB1_1.csv, A003SB1_1.csv  (skipping)"
else
  mkdir -p "$EEG_DIR"
  info "Downloading EEG archive ..."
  download "$EEG_URL" "$WORK/eeg.zip"
  info "Extracting the two files the dataloader needs ..."
  unzip -o -j "$WORK/eeg.zip" "A001SB1_1.csv" "A003SB1_1.csv" -d "$EEG_DIR" >/dev/null
  info "Saved: $EEG_DIR/{A001SB1_1,A003SB1_1}.csv"
fi

# --- Power (UCI #235) -------------------------------------------------------
log "Power (Individual Household Electric Power Consumption, UCI #235)"
POWER_DIR="$DATA_DIR/Power"
POWER_TXT="$POWER_DIR/household_power_consumption.txt"
if [ "$FORCE" != "1" ] && [ -s "$POWER_TXT" ]; then
  info "Already present: $POWER_TXT  (skipping)"
else
  mkdir -p "$POWER_DIR"
  info "Downloading Power archive (~20 MB) ..."
  download "$POWER_URL" "$WORK/power.zip"
  info "Extracting household_power_consumption.txt ..."
  unzip -o -j "$WORK/power.zip" "household_power_consumption.txt" -d "$POWER_DIR" >/dev/null
  info "Saved: $POWER_TXT"
fi

# --- QMUL -------------------------------------------------------------------
log "QMUL (Queen Mary Multiview Face Dataset)"
QMUL_IMG_DIR="$DATA_DIR/QMUL/images"
# Treat as present only if a known required person folder has images.
if [ "$FORCE" != "1" ] && [ -d "$QMUL_IMG_DIR/AdamBGrey" ] && \
   [ -n "$(ls -A "$QMUL_IMG_DIR/AdamBGrey" 2>/dev/null)" ]; then
  info "Already present: $QMUL_IMG_DIR  (skipping)"
else
  # QMUL ships Sun-raster (.ras) images; convert them to .jpg with Pillow.
  need python3
  if ! python3 -c "import PIL" >/dev/null 2>&1; then
    info "Pillow not found; attempting to install it ..."
    python3 -m pip install --quiet Pillow \
      || die "Pillow is required to convert QMUL images. Install it with: pip install Pillow"
  fi
  mkdir -p "$QMUL_IMG_DIR"
  info "Downloading QMUL archive (~40 MB, from Web Archive) ..."
  download "$QMUL_URL" "$WORK/qmul.zip"
  info "Extracting ..."
  unzip -q -o "$WORK/qmul.zip" -d "$WORK/qmul"
  SRC_DIR="$WORK/qmul/QMUL_360degreeViewSphere_FaceDatabase/Set1_Greyscale"
  [ -d "$SRC_DIR" ] || die "Unexpected QMUL archive layout; $SRC_DIR not found."
  info "Converting .ras images to .jpg (this takes a moment) ..."
  QMUL_SRC="$SRC_DIR" QMUL_DST="$QMUL_IMG_DIR" python3 - <<'PY'
import os
from PIL import Image

src = os.environ["QMUL_SRC"]
dst = os.environ["QMUL_DST"]
folders = sorted(f for f in os.listdir(src) if os.path.isdir(os.path.join(src, f)))
total = 0
for folder in folders:
    sdir = os.path.join(src, folder)
    ddir = os.path.join(dst, folder)
    os.makedirs(ddir, exist_ok=True)
    for cf in os.listdir(sdir):
        if cf.startswith('.') or 'ras' not in cf:
            continue
        Image.open(os.path.join(sdir, cf)).convert('RGB').save(
            os.path.join(ddir, cf.replace('ras', 'jpg')))
        total += 1
print(f"    Converted {total} images into {len(folders)} folders")
PY
  info "Saved: $QMUL_IMG_DIR"
fi

# ===========================================================================
log "All datasets prepared."
info "Datasets live under $DATA_DIR and are git-ignored (kept local only)."
