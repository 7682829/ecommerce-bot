@echo off
echo ============================================
echo E-Commerce Chatbot - Quick Start
echo ============================================
echo.
echo Starting Backend Server...
echo.

cd /d "%~dp0server"
start "Backend Server" cmd /k "set PORT=5000 && set FLASK_ENV=development && venv\Scripts\python.exe app.py"

echo Backend started! Waiting 10 seconds before starting frontend...
timeout /t 10 /nobreak >nul

echo.
echo Starting Frontend Server...
echo.

cd /d "%~dp0apps\web"
start "Frontend Server" cmd /k "npm run dev"

echo.
echo ============================================
echo Both servers are starting!
echo ============================================
echo.
echo Backend:  http://localhost:5000
echo Frontend: http://localhost:3000
echo.
echo Press any key to exit this window...
pause >nul
