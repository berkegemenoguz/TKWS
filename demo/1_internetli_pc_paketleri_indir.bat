@echo off
rem INTERNETI OLAN bilgisayarda bir kez calistir. Python 3.12 (64-bit Windows) ile ayni surum olmali.
rem Sonuc: "wheelhouse" klasoru. Bu klasoru demo paketiyle birlikte demo bilgisayarina tasi.
cd /d "%~dp0"
py -3.12 -m pip download -r requirements_demo.txt -d wheelhouse
if errorlevel 1 (echo HATA: indirme basarisiz & exit /b 1)
echo Tamam. wheelhouse klasoru hazir.
pause
