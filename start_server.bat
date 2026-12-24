@echo off
cd /d "%~dp0"
echo Starting StrokeGuard backend on http://127.0.0.1:8000
echo.
"%~dp0.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
echo.
echo Backend stopped (exit code %ERRORLEVEL%).
