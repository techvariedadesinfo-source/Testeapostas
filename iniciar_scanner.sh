#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -f ".deps_ok" ]; then
  echo "[1/2] Instalando bibliotecas na primeira execucao..."
  python3 -m pip install -r requirements.txt
  echo "ok" > .deps_ok
fi

echo "[2/2] Iniciando Sports EV Lab (a cada 15 min). Ctrl+C para parar."
while true; do
  echo "--------------------------------------------------------"
  echo "Rodada iniciada em $(date -u '+%Y-%m-%d %H:%M UTC')"
  echo "--------------------------------------------------------"
  python3 daily_scanner.py
  echo "Aguardando 15 minutos..."
  sleep 900
done
