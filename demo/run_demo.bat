@echo off
rem Starts the demo (no internet needed). Extra arguments are passed through, for example: run_demo.bat --bundle models\v0
cd /d "%~dp0"
set TF_CPP_MIN_LOG_LEVEL=2
.venv312\Scripts\python.exe demo.py %*
