@echo off
chcp 65001 >nul
title Sports EV Lab - Scanner Automatico (15 min)
cd /d "%~dp0"

echo ========================================================
echo   Sports EV Lab - Scanner Automatico (a cada 15 min)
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

echo [2/2] Iniciando monitoramento continuo. Pressione Ctrl+C para parar.
echo.

:loop
echo --------------------------------------------------------
echo Rodada iniciada em %date% %time%
echo --------------------------------------------------------
python daily_scanner.py
echo.
echo Aguardando 15 minutos para a proxima rodada...
timeout /t 900 /nobreak >nul
goto loop
