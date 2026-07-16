#!/bin/bash
# yvvyee: wait until the BVI-DVC transfer completes (expected file count reached
# yvvyee: and total size stable across two checks), then launch the training sweep.
# yvvyee: Usage: scripts/wait_and_train.sh [out_dir]
# yvvyee: Env:   NNIF_EXPECT (default 200), NNIF_DATA, NNIF_FRAMES, NNIF_PROB
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${NNIF_DATA:-$HOME/SSD/dataset/BVI-DVC/YUV}"
EXPECT="${NNIF_EXPECT:-200}"

while :; do
  n=$(ls "$DATA"/*.yuv 2>/dev/null | wc -l)
  s1=$(du -sb "$DATA" 2>/dev/null | cut -f1)
  sleep 300
  s2=$(du -sb "$DATA" 2>/dev/null | cut -f1)
  if [ "$n" -ge "$EXPECT" ] && [ -n "$s1" ] && [ "$s1" = "$s2" ]; then
    echo "[$(date '+%m-%d %H:%M:%S')] transfer complete: $n files, size stable ($s2 bytes)"
    break
  fi
  echo "[$(date '+%m-%d %H:%M:%S')] waiting: $n/$EXPECT files, size $s1 -> $s2"
done

exec bash "$ROOT/scripts/train_bvidvc.sh" "$@"
