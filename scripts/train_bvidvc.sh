#!/bin/bash
# yvvyee: in-encoder RL training over BVI-DVC. Each encode IS a training run:
# yvvyee: the dual-RD probe inside EncCu feeds the policy-gradient trainer, and
# yvvyee: the shared NNIF_TRAIN directory carries the checkpoint from sequence
# yvvyee: to sequence (auto-resume in CoeffFirTrainer). QP rotates over the CTC set.
# yvvyee: Usage: scripts/train_bvidvc.sh [out_dir]
# yvvyee: Env:   NNIF_FRAMES (default 64), NNIF_DATA (default $HOME/SSD/dataset/BVI-DVC/YUV),
# yvvyee:        NNIF_PROB (default 0.25), NNIF_CFG (default GOP16 cfg -- ECM 4K with
# yvvyee:        GOP32 keeps ~33 pictures in flight at ~4 GB each and kernel-OOMs
# yvvyee:        even on a 125 GB machine; GOP16 halves the in-flight footprint)
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$(ls "$ROOT"/bin/*/gcc-*/x86_64/release/EncoderApp 2>/dev/null | head -1)"
# yvvyee: default = fast tool settings + GOP16 structure override (layered -c);
# yvvyee: NNIF_CFG replaces the whole stack with a single cfg when set
if [ -n "${NNIF_CFG:-}" ]; then
  CFGARGS=(-c "$NNIF_CFG")
else
  CFGARGS=(-c "$ROOT/cfg/encoder_randomaccess_ecm_fast.cfg" -c "$ROOT/cfg/nnif_gop16_override.cfg")
fi
DATA="${NNIF_DATA:-$HOME/SSD/dataset/BVI-DVC/YUV}"
FRAMES="${NNIF_FRAMES:-64}"
OUT="${1:-$ROOT/train_out}"
if [ -z "$BIN" ]; then echo "EncoderApp not found under $ROOT/bin"; exit 1; fi
mkdir -p "$OUT/logs"

QPS=(22 27 32 37 42)
i=0
for f in "$DATA"/*.yuv; do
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
  echo "[$(date '+%m-%d %H:%M:%S')] seq#$i $name ${wdt}x${hgt}@${fps} qp$qp f$FRAMES"
  NNIF_TRAIN="$OUT" NNIF_PROB="${NNIF_PROB:-0.25}" \
    "$BIN" "${CFGARGS[@]}" -i "$f" -wdt "$wdt" -hgt "$hgt" -fr "$fps" -f "$FRAMES" -q "$qp" \
    --InputBitDepth=10 --IntraPeriod=32 -b /dev/null -o "" > "$log" 2>&1
  grep -a "NNIF TRAIN. exit" "$log" || echo "  (no trainer exit line, check $log)"
done
echo "training sweep complete: $OUT"
