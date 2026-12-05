#!/usr/bin/env bash
# Merge Qwen4-35B-A3B-W4A16-FP8PLE weights with the 5 missing HuggingFace
# processor files from Qwen4-35B-A3B-NVFP4 into a clean read-only symlink dir.
# Non-destructive: neither original model directory is modified.
set -euo pipefail

W4A16_DIR="${1:-}"
NVFP4_DIR="${2:-}"
OUT_DIR="${3:-./w4a16_model}"

if [[ -z "$W4A16_DIR" || -z "$NVFP4_DIR" ]]; then
  echo "Usage: $0 <path-to-Qwen4-35B-A3B-W4A16-FP8PLE> <path-to-Qwen4-35B-A3B-NVFP4> [output-symlink-dir]" >&2
  exit 1
fi

W4A16_DIR=$(realpath "$W4A16_DIR")
NVFP4_DIR=$(realpath "$NVFP4_DIR")
mkdir -p "$OUT_DIR"
OUT_DIR=$(realpath "$OUT_DIR")

MISSING_PROCESSOR_FILES=(
  preprocessor_config.json
  processing_qwen4.py
  processor_config.json
  qwen4_detector.py
  video_preprocessor_config.json
)

for item in "$W4A16_DIR"/*; do
  base=$(basename "$item")
  ln -sfn "$item" "$OUT_DIR/$base"
done

for f in "${MISSING_PROCESSOR_FILES[@]}"; do
  if [[ ! -e "$OUT_DIR/$f" ]]; then
    if [[ ! -e "$NVFP4_DIR/$f" ]]; then
      echo "ERROR: Missing required processor file: $NVFP4_DIR/$f" >&2
      exit 2
    fi
    ln -sfn "$NVFP4_DIR/$f" "$OUT_DIR/$f"
    echo "Linked missing processor file: $f"
  fi
done

echo "Ready: $OUT_DIR"
