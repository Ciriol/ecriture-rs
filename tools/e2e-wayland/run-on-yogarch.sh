#!/bin/sh
# Tests E2E automatisés d'ecriture-rs sur yogarch via wayland-mcp.
#
# Déroulé :
#   1. rsync du dépôt vers yogarch:~/Projets/ecriture-rs
#   2. build release (app + e2e-wayland + ydotool-shim)
#   3. installation des shims ~/.local/bin/{grim,ydotool} (capture via le socket
#      IPC niri, entrée via /dev/uinput — groupe input, pas de root)
#   4. lancement de l'app dans la session niri (plein écran via niri msg)
#   5. exécution du harnais MCP (src/bin/e2e-wayland.rs) qui pilote wayland-mcp
#   6. rapatriement des artefacts dans ./e2e-artifacts/
#
# Prérequis sur yogarch : session niri active, wayland-mcp installé dans
# ~/.local/bin/wayland-mcp, uv/venv inutile ici (le harnais parle MCP en
# stdio direct), groupe `input` (pour /dev/uinput).
#
# Usage :  sh tools/e2e-wayland/run-on-yogarch.sh [host]   (défaut: yogarch)

set -eu

HOST="${1:-yogarch}"
ART_LOCAL="./e2e-artifacts"
ART_REMOTE="/tmp/e2e-wayland"
HERE="$(cd "$(dirname "$0")/../.." && pwd)"

echo "==> sync du dépôt vers $HOST (~/Projets/ecriture-rs, tar over ssh)"
tar -C "$HERE" -czf - --exclude=./target --exclude=./exports --exclude=./e2e-artifacts --exclude=./.git . \
    | ssh -o BatchMode=yes "$HOST" 'mkdir -p "$HOME/Projets/ecriture-rs" && tar -xzf - -C "$HOME/Projets/ecriture-rs"'

echo "==> build + lancement E2E sur $HOST"
ssh -o BatchMode=yes "$HOST" sh -s <<'REMOTE'
set -eu
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-1}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
sock=$(ls "$XDG_RUNTIME_DIR"/niri.wayland-1.*.sock 2>/dev/null | head -1)
[ -n "$sock" ] && export NIRI_SOCKET="$sock"

cd "$HOME/Projets/ecriture-rs"
cargo build --release --bin ecriture-rs --bin e2e-wayland

pkill -f "target/release/ecriture-rs" 2>/dev/null || true
rm -rf "$HOME/Projets/ecriture-rs/exports" /tmp/e2e-wayland
mkdir -p /tmp/e2e-wayland

# Lance l'app dans la session (plein écran géré par le harnais via niri msg).
cd "$HOME/Projets/ecriture-rs"
setsid nohup ./target/release/ecriture-rs --record-input /tmp/e2e-wayland/events.jsonl \
    > /tmp/e2e-wayland/app.log 2>&1 < /dev/null &
sleep 4

E2E_DEBUG_WIDGETS=1 ./target/release/e2e-wayland --artifacts /tmp/e2e-wayland
rc=$?

pkill -f "target/release/ecriture-rs" 2>/dev/null || true
exit $rc
REMOTE
rc=$?

echo "==> rapatriement des artefacts (rc E2E=$rc)"
rm -rf "$ART_LOCAL"
scp -r -q "$HOST:$ART_REMOTE" "$ART_LOCAL" || true
echo "==> artefacts dans $ART_LOCAL"
ls "$ART_LOCAL" 2>/dev/null || true
exit $rc
