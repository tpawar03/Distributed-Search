#!/usr/bin/env bash
# Bootstrap a Jetstream2 Ubuntu 22.04 VM for this project.
# Run on every VM (coordinator + workers + Kafka host).
set -euo pipefail

echo "[provision] updating apt"
sudo apt-get update -y
sudo apt-get install -y \
    python3.10 python3.10-venv python3.10-dev \
    build-essential git curl \
    docker.io docker-compose-plugin

echo "[provision] adding current user to docker group (log out/in to take effect)"
sudo usermod -aG docker "$USER" || true

echo "[provision] opening firewall ports (if ufw is active)"
if sudo ufw status | grep -q "Status: active"; then
    sudo ufw allow 50050:50053/tcp  # worker + coordinator gRPC
    sudo ufw allow 8000/tcp         # coordinator REST
    sudo ufw allow 9092/tcp         # Kafka (only needed on Kafka VM)
fi

echo "[provision] creating venv"
python3.10 -m venv ~/venv
# shellcheck source=/dev/null
source ~/venv/bin/activate
pip install --upgrade pip wheel

if [[ -f requirements.txt ]]; then
    pip install -r requirements.txt
else
    echo "[provision] WARNING: run from repo root to install requirements.txt"
fi

echo "[provision] done. Activate with: source ~/venv/bin/activate"
