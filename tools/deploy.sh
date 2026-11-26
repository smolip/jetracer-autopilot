#!/bin/sh
# Nahraje kód z tohoto repa na Jetson do ~/jetracer-autopilot (data/ na Jetsonu zůstanou)
# a restartuje aplikaci.   Použití: tools/deploy.sh 172.20.10.2
set -e
HOST="${1:?Zadej IP Jetsonu, např. tools/deploy.sh 172.20.10.2}"
cd "$(dirname "$0")/.."
rsync -az --delete --exclude .git/ --exclude .venv/ --exclude data/ --exclude training/cache/ \
  --exclude training/runs/ --exclude '__pycache__/' ./ "jetson@$HOST:jetracer-autopilot/"
ssh "jetson@$HOST" 'sudo systemctl restart jetracer-autopilot && echo "Restartováno."'
