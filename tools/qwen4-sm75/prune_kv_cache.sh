#!/usr/bin/env bash
# Disk-cap auto-pruner for vLLM FileSystemTierManager KV cache (.bin chunks).
# vLLM's FileSystemTierManager does not evict old files on disk automatically;
# run this script hourly via cron (e.g. /etc/cron.d/qwen4-kv-cache-prune).
set -euo pipefail

CACHE_DIR="${CACHE_DIR:-/mnt/docker/qwen4-kv-cache}"
HIGH_WATER_GIB="${HIGH_WATER_GIB:-100}"
LOW_WATER_GIB="${LOW_WATER_GIB:-85}"
HIGH_WATER_BYTES=$((HIGH_WATER_GIB * 1024 * 1024 * 1024))
LOW_WATER_BYTES=$((LOW_WATER_GIB * 1024 * 1024 * 1024))
DRY_RUN=0

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

if [[ ! -d "$CACHE_DIR" ]]; then
  echo "[$(date -Is)] Cache dir $CACHE_DIR does not exist, skipping."
  exit 0
fi

TOTAL_BYTES=$(du -sb "$CACHE_DIR" | awk '{print $1}')
HUMAN_SIZE=$(numfmt --to=iec-i --suffix=B "$TOTAL_BYTES")

if (( TOTAL_BYTES <= HIGH_WATER_BYTES )); then
  echo "[$(date -Is)] OK: $HUMAN_SIZE ($TOTAL_BYTES bytes) <= ${HIGH_WATER_GIB}GiB cap."
  exit 0
fi

echo "[$(date -Is)] PRUNE: $HUMAN_SIZE ($TOTAL_BYTES bytes) > ${HIGH_WATER_GIB}GiB cap; pruning down to ${LOW_WATER_GIB}GiB (dry_run=$DRY_RUN)..."

FREED=0
NEED_FREE=$((TOTAL_BYTES - LOW_WATER_BYTES))
DELETED_COUNT=0

# Use max(atime, mtime) so pruning works safely on both relatime and noatime mounts.
while IFS=$'\t' read -r ts size path; do
  if (( FREED >= NEED_FREE )); then
    break
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "DRY-RUN rm: $path ($size bytes, ts=$ts)"
  else
    rm -f -- "$path"
  fi
  FREED=$((FREED + size))
  DELETED_COUNT=$((DELETED_COUNT + 1))
done < <(find "$CACHE_DIR" -type f -name "*.bin" -printf "%A@\t%T@\t%s\t%p\n" | awk -F"\t" '{ts = ($1 > $2 ? $1 : $2); printf "%.3f\t%s\t%s\n", ts, $3, $4}' | sort -n)

if [[ "$DRY_RUN" -eq 0 && -d "$CACHE_DIR/tier0" ]]; then
  find "$CACHE_DIR/tier0" -mindepth 2 -type d -empty -delete 2>/dev/null || true
fi

echo "[$(date -Is)] Done: removed=$DELETED_COUNT files, freed=$(numfmt --to=iec-i --suffix=B "$FREED") (dry_run=$DRY_RUN)."
