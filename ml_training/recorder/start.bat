@echo off
rem Opens the recording page. Double-click this file.
cd /d "%~dp0..\.."
set PYTHONDONTWRITEBYTECODE=1
backend\venv\Scripts\python.exe -m ml_training.recorder %*
pause
