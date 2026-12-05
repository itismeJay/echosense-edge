#!/bin/bash
# Prepare a Raspberry Pi 5 to run ONLY the EchoSense edge. Runs ON the Pi, is
# idempotent (safe to re-run after every push_to_pi.sh).
#   sudo deploy/pi/setup_pi.sh [--no-start]
# Env: EDGE_DIR (default: this checkout), EDGE_USER (default echosense),
#      DRY_RUN=1 prints every change instead of making it (used by tests),
#      SKIP_WIFI=1 skips the Wi-Fi setup service.
set -euo pipefail

EDGE_DIR="${EDGE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
EDGE_USER="${EDGE_USER:-echosense}"
START=1
[ "${1:-}" = "--no-start" ] && START=0
DRY="${DRY_RUN:-0}"
SRC="$EDGE_DIR/deploy/pi"
VENV="$EDGE_DIR/echosense-env"
APT_PACKAGES="python3-venv python3-dev python3-pyaudio portaudio19-dev espeak-ng \
alsa-utils network-manager avahi-daemon libnss-mdns libsndfile1 rsync"

say() { printf '\n[setup] %s\n' "$*"; }
warn() { printf '[setup] WARNING: %s\n' "$*" >&2; }
run() { if [ "$DRY" = 1 ]; then echo "DRY: $*"; else "$@"; fi; }
as_user() { run runuser -u "$EDGE_USER" -- "$@"; }
# write_file DEST MODE  (content on stdin)
write_file() {
  if [ "$DRY" = 1 ]; then echo "DRY: write $1 mode $2"; cat >/dev/null; return; fi
  local tmp; tmp="$(mktemp)"; cat >"$tmp"; install -m "$2" "$tmp" "$1"; rm -f "$tmp"
}

if [ "$DRY" != 1 ] && [ "$(id -u)" -ne 0 ]; then echo "run with sudo" >&2; exit 1; fi
case "$EDGE_DIR" in /*) ;; *) echo "EDGE_DIR must be absolute" >&2; exit 2 ;; esac
[ -f "$EDGE_DIR/main.py" ] || { echo "no main.py in $EDGE_DIR" >&2; exit 2; }

say "1/8 apt packages"
run apt-get update -qq
run env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $APT_PACKAGES
PYV="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo none)"
[ "$PYV" = "3.11" ] || warn "python3 is $PYV; requirements.txt is pinned for 3.11 (Raspberry Pi OS Bookworm)"

say "2/8 mDNS (.local names) and NetworkManager"
run systemctl enable --now avahi-daemon NetworkManager
if ! grep -q 'mdns4_minimal' /etc/nsswitch.conf 2>/dev/null; then
  warn "/etc/nsswitch.conf has no mdns4_minimal; adding it to the hosts line"
  run sed -i 's/^hosts:.*files/& mdns4_minimal [NOTFOUND=return]/' /etc/nsswitch.conf
fi

say "3/8 Python venv ($VENV)"
if [ ! -x "$VENV/bin/python3" ]; then
  as_user python3 -m venv --system-site-packages "$VENV"
fi
as_user "$VENV/bin/pip" install -q --upgrade pip
as_user "$VENV/bin/pip" install -q -r "$EDGE_DIR/requirements.txt"

say "4/8 groups (audio, netdev, gpio) + NetworkManager permission for netdev"
for group in audio netdev gpio; do
  if getent group "$group" >/dev/null && ! id -nG "$EDGE_USER" 2>/dev/null | grep -qw "$group"; then
    run usermod -aG "$group" "$EDGE_USER"
  fi
done
write_file /etc/polkit-1/rules.d/50-echosense-networkmanager.rules 0644 <<'EOF'
// EchoSense: let the netdev group run nmcli Wi-Fi scans/changes without sudo.
polkit.addRule(function(action, subject) {
  if (action.id.indexOf("org.freedesktop.NetworkManager.") == 0 &&
      subject.isInGroup("netdev")) {
    return polkit.Result.YES;
  }
});
EOF

say "5/8 edge.env and folders"
if [ -f "$EDGE_DIR/edge.env" ]; then
  run chown "$EDGE_USER:$EDGE_USER" "$EDGE_DIR/edge.env"
  run chmod 600 "$EDGE_DIR/edge.env"
else
  warn "no $EDGE_DIR/edge.env: copy it with push_to_pi.sh (the edge will not start)"
fi
run install -d -o "$EDGE_USER" -g "$EDGE_USER" -m 0750 "$EDGE_DIR/data" "$EDGE_DIR/logs"

say "6/8 Wi-Fi setup service"
if [ "${SKIP_WIFI:-0}" = 1 ]; then
  echo "skipped (SKIP_WIFI=1)"
elif run "$VENV/bin/python3" -m provisioning.wifi_setup preflight --interface wlan0; then
  run install -d -m 700 /etc/echosense
  if [ ! -f /etc/echosense/wifi-setup.json ]; then
    echo ">>> One-time setup hotspot + portal passwords follow. Write them on the setup card."
    run "$VENV/bin/python3" -m provisioning.wifi_setup bootstrap \
      --interface wlan0 --output /etc/echosense/wifi-setup.json
  fi
  run "$EDGE_DIR/deploy/install-wifi-setup.sh" "$EDGE_DIR"
  run systemctl enable echosense-wifi-setup.service
else
  warn "Wi-Fi preflight failed: setup service NOT enabled (see docs/WIFI_PROVISIONING.md)"
fi

say "7/8 edge service"
sed -e "s|/home/echosense/echosense-edge|$EDGE_DIR|g" \
    -e "s|^User=.*|User=$EDGE_USER|" -e "s|^Group=.*|Group=$EDGE_USER|" \
    "$SRC/echosense-edge.service" | write_file /etc/systemd/system/echosense-edge.service 0644
if [ -f /etc/systemd/system/echosense.service ] || systemctl cat echosense.service >/dev/null 2>&1; then
  run systemctl disable --now echosense.service || true   # legacy unit, same mic
fi
run systemctl daemon-reload
run systemctl enable echosense-edge.service
if [ "$START" = 1 ]; then run systemctl restart echosense-edge.service; fi

say "8/8 checks"
BACKEND="$(sed -n 's/^ECHOSENSE_BACKEND_BASE_URL=//p' "$EDGE_DIR/edge.env" 2>/dev/null | head -1 | tr -d '"')"
HOST="$(printf '%s' "$BACKEND" | sed -E 's#^[a-z]+://([^/:]+).*#\1#')"
if [ -n "$HOST" ]; then
  if getent hosts "$HOST" >/dev/null; then echo "backend host $HOST resolves: OK"
  else warn "backend host $HOST does not resolve yet (Mac awake and on the same hotspot?)"; fi
fi
command -v espeak-ng >/dev/null && echo "espeak-ng: OK" || warn "espeak-ng missing"
arecord -l 2>/dev/null | grep -qi emeet && echo "EMEET mic: OK" || warn "EMEET mic not listed by arecord -l"
echo "Logs: journalctl -u echosense-edge -f"
