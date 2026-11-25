#!/bin/bash
# Copy the edge to the Pi and run setup_pi.sh there. Runs on the Mac.
#   deploy/pi/push_to_pi.sh [--host echosense@echosense.local] [--identity FILE]
#                           [--no-setup] [--dry-run]
# Copies the code (no venv/.git/data/logs), every file in docs/PI_FILES.md that
# exists here, and a Pi edge.env made from this Mac's edge.env with:
#   ECHOSENSE_BACKEND_BASE_URL=http://<this Mac's LocalHostName>.local:8000
#   ECHOSENSE_BACKEND_FALLBACK_URL=http://<this Mac's current IP>:8000
#   ECHOSENSE_PREFERRED_MICROPHONE=EMEET, Cebuano Whisper model path.
# Never prints edge.env contents.
set -euo pipefail

HOST="echosense@echosense.local"
REMOTE_DIR="echosense-edge"
IDENTITY=""
SETUP=1
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --identity) IDENTITY="$2"; shift 2 ;;
    --no-setup) SETUP=0; shift ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
run() { if [ "$DRY" = 1 ]; then echo "DRY: $*"; else "$@"; fi; }

MAC_NAME="${ECHOSENSE_MAC_HOSTNAME:-$(scutil --get LocalHostName 2>/dev/null || hostname -s)}"
MAC_IP="${ECHOSENSE_MAC_IP:-$(ipconfig getifaddr en0 2>/dev/null || true)}"
PRIMARY="http://${MAC_NAME}.local:8000"
FALLBACK="${MAC_IP:+http://${MAC_IP}:8000}"

# Pi edge.env: Mac file minus the keys we override, then the Pi values.
# (config.py keeps the FIRST value of a key, so the old ones must go.)
[ -f edge.env ] || { echo "no edge.env in $REPO (cp edge.env.example edge.env)" >&2; exit 2; }
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
OVERRIDE='^(ECHOSENSE_BACKEND_BASE_URL|ECHOSENSE_BACKEND_FALLBACK_URL|ECHOSENSE_PREFERRED_MICROPHONE|ECHOSENSE_WHISPER_MODEL|ECHOSENSE_PLATFORM|ECHOSENSE_NETWORK_INTERFACE|ECHOSENSE_HOSTNAME)='
umask 077
{
  grep -Ev "$OVERRIDE" edge.env || true
  echo ""
  echo "# --- Pi overrides written by deploy/pi/push_to_pi.sh ---"
  echo "ECHOSENSE_BACKEND_BASE_URL=$PRIMARY"
  if [ -n "$FALLBACK" ]; then echo "ECHOSENSE_BACKEND_FALLBACK_URL=$FALLBACK"; fi
  echo "ECHOSENSE_PREFERRED_MICROPHONE=EMEET"
  if [ -d models/sapinsapin_whisper-small-pld-ceb-ct2-int8 ]; then
    echo "ECHOSENSE_WHISPER_MODEL=models/sapinsapin_whisper-small-pld-ceb-ct2-int8"
  fi
} > "$WORK/edge.env"
echo "Pi backend: $PRIMARY  fallback: ${FALLBACK:-none}"

# Untracked files from docs/PI_FILES.md (only those present on this Mac).
PI_FILES=()
for f in models/emotion2vec_plus_base.onnx models/emotion2vec_plus_base.int8.onnx \
         yamnet.tflite yamnet_class_map.csv \
         models/sapinsapin_whisper-small-pld-ceb-ct2-int8; do
  if [ -e "$f" ]; then PI_FILES+=("$f"); else echo "skip (missing here): $f"; fi
done

RSYNC=(rsync -az --info=progress2 --human-readable)
rsync --version 2>/dev/null | grep -q 'version 3' || RSYNC=(rsync -az)

run ssh "$HOST" "mkdir -p $REMOTE_DIR/models $REMOTE_DIR/data"
run "${RSYNC[@]}" --delete \
  --exclude '.git/' --exclude 'venv/' --exclude 'echosense-env/' --exclude '.venv/' \
  --exclude 'data/' --exclude 'logs/' --exclude 'models/' --exclude '__pycache__/' \
  --exclude '*.pyc' --exclude 'edge.env' --exclude 'yamnet.tflite' \
  --exclude 'yamnet_class_map.csv' --exclude 'vosk-model*' --exclude 'graphify-out/' \
  ./ "$HOST:$REMOTE_DIR/"
if [ ${#PI_FILES[@]} -gt 0 ]; then
  run "${RSYNC[@]}" --relative "${PI_FILES[@]}" "$HOST:$REMOTE_DIR/"
fi
run rsync -a --chmod=F600 "$WORK/edge.env" "$HOST:$REMOTE_DIR/edge.env"
if [ -n "$IDENTITY" ]; then
  run rsync -a --chmod=F600 "$IDENTITY" "$HOST:$REMOTE_DIR/data/identity.json"
fi

if [ "$SETUP" = 1 ]; then
  run ssh -t "$HOST" "cd $REMOTE_DIR && sudo deploy/pi/setup_pi.sh"
fi
echo "Done. Follow logs: ssh $HOST journalctl -u echosense-edge -f"
