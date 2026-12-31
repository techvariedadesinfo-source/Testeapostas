#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -f ".deps_ok" ]; then
  echo "[1/2] Instalando bibliotecas na primeira execucao..."
  python3 -m pip install -r requirements.txt
  echo "ok" > .deps_ok
fi

echo "[2/2] Iniciando Sports EV Lab (a cada 15 min + Auto-Sync GitHub). Ctrl+C para parar."
while true; do
  echo "--------------------------------------------------------"
  echo "Rodada iniciada em $(date -u '+%Y-%m-%d %H:%M UTC')"
  echo "--------------------------------------------------------"
  python3 daily_scanner.py || true

  if command -v git >/dev/null 2>&1; then
    git add data/paper_trades_v3.csv data/shadow_log.csv data/pinnacle_shadow.csv results/daily_scan_latest.json >/dev/null 2>&1 || true
    if ! git diff --cached --quiet; then
      git commit -m "chore: pc scan $(date -u +'%Y-%m-%d %H:%M UTC')" >/dev/null 2>&1 || true
      git pull --rebase --autostash origin main >/dev/null 2>&1 || true
      if git push origin main >/dev/null 2>&1; then
        echo "[SYNC] Resultados enviados para o GitHub com sucesso!"
      else
        echo "[AVISO] Falha no git push. Tentara novamente na proxima rodada."
      fi
    else
      echo "[SYNC] Sem alteracoes novas para enviar."
    fi
  fi

  echo "Aguardando 15 minutos..."
  sleep 900
done
