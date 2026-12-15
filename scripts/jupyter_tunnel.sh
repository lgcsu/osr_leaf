#!/usr/bin/env bash
# Foreground SSH tunnel to the Jupyter (and TensorBoard) server on helena.
# Stays attached to the terminal on purpose; Ctrl+C closes the tunnel.
set -euo pipefail

# Logins and remote folders live in scripts/local.env (git-ignored; see local.env.example)
LOCAL_ENV="$(dirname "${BASH_SOURCE[0]}")/local.env"
if [ -f "$LOCAL_ENV" ]; then . "$LOCAL_ENV"; echo "settings: scripts/local.env"; fi
REMOTE="${REMOTE:-${HELENA_REMOTE:-helena}}"
JUPYTER_PORT="${JUPYTER_PORT:-8888}"
TENSORBOARD_PORT="${TENSORBOARD_PORT:-6006}"

echo "Tunneling to ${REMOTE}"
echo "  Jupyter:     http://localhost:${JUPYTER_PORT}"
echo "  TensorBoard: http://localhost:${TENSORBOARD_PORT}"
echo "Ctrl+C to close."

# ExitOnForwardFailure: die loudly if a local port is already taken instead of half-working
# ServerAlive*: notice a dead connection (sleep, wifi drop) within ~90s instead of hanging
exec ssh -N \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 \
    -L "${JUPYTER_PORT}:localhost:${JUPYTER_PORT}" \
    -L "${TENSORBOARD_PORT}:localhost:${TENSORBOARD_PORT}" \
    "${REMOTE}"
