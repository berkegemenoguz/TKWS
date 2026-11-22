@echo off
rem DEMO bilgisayarinda, internet GEREKMEDEN kurulum. Python 3.12 yuklu olmali (py -0 ile bak).
cd /d "%~dp0"
if not exist wheelhouse (echo HATA: wheelhouse klasoru yok & exit /b 1)
py -3.12 -m venv .venv312
if errorlevel 1 (echo HATA: Python 3.12 bulunamadi & exit /b 1)
.venv312\Scripts\python.exe -m pip install --no-index --find-links wheelhouse -r requirements_demo.txt
if errorlevel 1 (echo HATA: paket kurulumu basarisiz & exit /b 1)
.venv312\Scripts\python.exe kontrol.py
pause
