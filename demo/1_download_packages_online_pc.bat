@echo off
rem Run ONCE on a computer WITH internet access. It must have the same Python version as the demo computer (3.12, 64-bit Windows).
rem Result: a "wheelhouse" folder. Move this folder to the demo computer together with the demo package.
cd /d "%~dp0"
py -3.12 -m pip download -r requirements_demo.txt -d wheelhouse
if errorlevel 1 (echo ERROR: download failed & exit /b 1)
echo Done. The wheelhouse folder is ready.
pause
