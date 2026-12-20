@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000 " ^| findstr "LISTENING"') do (
    echo Stopping stale process PID %%a on port 8000...
    taskkill /F /PID %%a >nul 2>&1
)

echo Starting Master Resume Tailoring Engine UI on http://127.0.0.1:8000 ...
start "Resume Engine UI" cmd /k "cd /d "%~dp0" && .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload"
timeout /t 2 /nobreak >nul

start "" "http://127.0.0.1:8000"
if errorlevel 1 (
    echo [ERROR] Failed to open browser.
    pause
    exit /b 1
)
