@echo off
cd /d "%~dp0"
set PORT=5000
set FLASK_ENV=development
venv\Scripts\python.exe app.py
