@echo off
rem Installation on the DEMO computer, WITHOUT internet access. Python 3.12 must be installed (check with py -0).
cd /d "%~dp0"
if not exist wheelhouse (echo ERROR: wheelhouse folder not found & exit /b 1)
py -3.12 -m venv .venv312
if errorlevel 1 (echo ERROR: Python 3.12 not found & exit /b 1)
.venv312\Scripts\python.exe -m pip install --no-index --find-links wheelhouse -r requirements_demo.txt
if errorlevel 1 (echo ERROR: package installation failed & exit /b 1)
.venv312\Scripts\python.exe check_setup.py
pause
