@echo off
chcp 65001 >nul
title Sports EV Lab - Scanner Automatico (15 min + Auto-Sync GitHub)
cd /d "%~dp0"

echo ========================================================
echo   Sports EV Lab - Scanner Automatico (15 min + GitHub)
echo ========================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERRO] Python nao encontrado. Instale em https://www.python.org/
    echo Marque a opcao "Add Python to PATH" durante a instalacao.
    pause
    exit /b 1
)

if not exist ".deps_ok" (
    echo [1/2] Instalando bibliotecas na primeira execucao...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERRO] Falha ao instalar dependencias.
        pause
        exit /b 1
    )
    echo ok > ".deps_ok"
    echo.
)

echo [2/2] Iniciando monitoramento continuo com Auto-Sync no GitHub.
echo Pressione Ctrl+C para parar.
echo.

:loop
echo --------------------------------------------------------
echo Rodada iniciada em %date% %time%
echo --------------------------------------------------------
python daily_scanner.py

where git >nul 2>nul
if not errorlevel 1 (
    git add data/paper_trades_v3.csv data/shadow_log.csv data/pinnacle_shadow.csv results/daily_scan_latest.json >nul 2>nul
    git diff --cached --quiet
    if errorlevel 1 (
        git commit -m "chore: pc scan %date% %time%" >nul 2>nul
        git pull --rebase --autostash origin main >nul 2>nul
        git push origin main >nul 2>nul
        if errorlevel 1 (
            echo [AVISO] Falha no git push ^(verifique login/internet^). Tentara novamente na proxima rodada.
        ) else (
            echo [SYNC] Resultados enviados para o GitHub com sucesso!
        )
    ) else (
        echo [SYNC] Sem alteracoes novas para enviar.
    )
)

echo.
echo Aguardando 15 minutos para a proxima rodada...
timeout /t 900 /nobreak >nul
goto loop
