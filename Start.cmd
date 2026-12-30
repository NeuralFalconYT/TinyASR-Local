@echo off
cd /d "%~dp0" || exit /b 1
python -X utf8 tinyasr_webui.py
if errorlevel 1 pause
