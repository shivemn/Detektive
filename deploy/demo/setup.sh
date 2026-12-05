#!/usr/bin/env bash
# One-time setup of the public demo on a fresh Ubuntu server, written for
# Oracle Cloud's Always Free Ampere A1 (arm64, Ubuntu 24.04). From a clone of
# the repository, as a user with sudo:
#
#   bash deploy/demo/setup.sh
#
# It installs Docker, opens ports 80 and 443 in the server's own firewall,
# writes .env, fetches the trained models if they are missing, builds and
# starts the stack, and installs the timer that restarts the replay. It does
# not fetch the dataset: put HI-Small_Trans.csv in data/raw first (docs/demo.md).
# Running it again is safe.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
MODELS_URL=${MODELS_URL:-https://github.com/shivemn/detektive/releases/download/models-hi-small-v1/detektive-models-hi-small.tgz}

if [ ! -f data/raw/HI-Small_Trans.csv ]; then
  echo "data/raw/HI-Small_Trans.csv is missing: see docs/demo.md, step 4" >&2
  exit 1
fi

if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

# Oracle's Ubuntu images let in only SSH: allow the web, and keep it allowed
# after a reboot (Oracle's own security list must allow it too: docs/demo.md)
if ! sudo iptables -C INPUT -p tcp -m multiport --dports 80,443 -j ACCEPT 2>/dev/null; then
  sudo iptables -I INPUT -p tcp -m multiport --dports 80,443 -j ACCEPT
  sudo iptables -I INPUT -p udp --dport 443 -j ACCEPT
  if command -v netfilter-persistent >/dev/null; then sudo netfilter-persistent save; fi
fi

if [ ! -f .env ]; then
  ip=$(curl -fsS https://api.ipify.org)
  # a name for the bare IP, so Let's Encrypt can issue a certificate
  host=${DEMO_HOST:-${ip//./-}.sslip.io}
  cat > .env <<ENV
DEMO_HOST=$host
GRAFANA_ADMIN_PASSWORD=$(openssl rand -hex 16)
DETEKTIVE_MODEL=/models
DETEKTIVE_NETWORK=/models/network
ENV
  echo "wrote .env for https://$host"
fi

if [ ! -f models/model.json ]; then
  curl -fsSL "$MODELS_URL" | tar -xz -C models
fi

sudo docker compose -f compose.yaml -f deploy/demo/compose.demo.yaml up -d --build
sudo DEMO_SPEED="${DEMO_SPEED:-200}" bash deploy/demo/cycle.sh

sed "s#@REPO@#$REPO#" deploy/demo/detektive-demo.service | sudo tee /etc/systemd/system/detektive-demo.service >/dev/null
sudo cp deploy/demo/detektive-demo.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now detektive-demo.timer

# shellcheck source=/dev/null
. ./.env
echo "The demo is starting at https://$DEMO_HOST (the first certificate can take a minute)."
