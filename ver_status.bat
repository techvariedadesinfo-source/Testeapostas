@echo off
chcp 65001 >nul
title Sports EV Lab - Status da Banca
cd /d "%~dp0"

python daily_scanner.py --status
echo.
pause
