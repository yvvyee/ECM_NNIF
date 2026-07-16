#!/bin/bash
# yvvyee: in-encoder RL training over BVI-DVC (all 200 sequences, all 64 frames).
# yvvyee: Each encode IS a training run: the dual-RD probe inside EncCu feeds the
# yvvyee: policy-gradient trainer, and the shared NNIF_TRAIN directory carries the
# yvvyee: checkpoint from sequence to sequence (auto-resume in CoeffFirTrainer).
# yvvyee: Sequences are ordered smallest-resolution first to maximise early
# yvvyee: reward updates per wall-clock hour. QP rotates over the CTC set.
# yvvyee: Usage: scripts/train_bvidvc.sh [out_dir]
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/bin/ninja/gcc-13.3/x86_64/release/EncoderApp"
CFG="$ROOT/cfg/encoder_randomaccess_ecm_fast.cfg"
DATA=/home/ywlee/SSD/dataset/BVI-DVC/YUV
OUT="${1:-$ROOT/train_out}"
mkdir -p "$OUT/logs"

QPS=(22 27 32 37 42)
i=0
for f in $(ls "$DATA"/*.yuv | awk -F_ '{print $2, $0}' | sort -n | cut -d' ' -f2); do
  name=$(basename "$f" .yuv)
  geo=$(echo "$name" | grep -oE '[0-9]+x[0-9]+' | head -1)
  wdt=${geo%x*}
  hgt=${geo#*x}
  fps=$(echo "$name" | grep -oE '[0-9]+fps' | tr -d 'fps')
  qp=${QPS[$((i % ${#QPS[@]}))]}
  i=$((i + 1))
  log="$OUT/logs/${name}_qp${qp}.log"
  if [ -s "$log" ] && grep -aq "NNIF TRAIN. exit" "$log"; then
    echo "[skip] $name qp$qp (already trained)"
    continue
  fi
  echo "[$(date '+%m-%d %H:%M:%S')] seq#$i $name ${wdt}x${hgt}@${fps} qp$qp"
  NNIF_TRAIN="$OUT" NNIF_PROB="${NNIF_PROB:-0.25}" \
    "$BIN" -c "$CFG" -i "$f" -wdt "$wdt" -hgt "$hgt" -fr "$fps" -f 64 -q "$qp" \
    --InputBitDepth=10 --IntraPeriod=32 -b /dev/null -o "" > "$log" 2>&1
  grep -a "NNIF TRAIN. exit" "$log" || echo "  (no trainer exit line, check $log)"
done
echo "training sweep complete: $OUT"
