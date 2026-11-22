@echo off
rem Demoyu baslatir (internet gerekmez). Ek argumanlar aynen gecirilir, ornek: run_demo.bat --bundle models\v0
cd /d "%~dp0"
set TF_CPP_MIN_LOG_LEVEL=2
.venv312\Scripts\python.exe demo.py %*
