#!/usr/bin/env bash
# Copy the code and config to the edge Pi and restart its server (the so101-edge user service).
# usage: scripts/deploy_edge.sh [SSH_HOST]   (default: so101-pi, an alias in ~/.ssh/config)
set -euo pipefail
host="${1:-so101-pi}"
cd "$(dirname "$0")/.."
rsync -a --delete --exclude __pycache__ --exclude '*.egg-info' src config scripts pyproject.toml "$host":so101_zero_shot/
ssh "$host" 'systemctl --user restart so101-edge && sleep 2 && systemctl --user is-active so101-edge'
