@echo off
rem ZT Transport launcher for Windows: creates .venv, installs requirements, starts the server.
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"

where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
%PY% --version >nul 2>nul || (echo Python not found. Install Python 3.9-3.13 from python.org and tick "Add python.exe to PATH". & pause & exit /b 1)
%PY% --version

rem A .venv copied from macOS/Linux has no Scripts folder and cannot be used on Windows: recreate it.
if exist ".venv" if not exist ".venv\Scripts\activate.bat" (
    echo Removing virtual environment copied from another OS...
    rmdir /s /q ".venv"
)
if not exist ".venv\Scripts\activate.bat" (
    echo Creating virtual environment...
    %PY% -m venv .venv || (echo Failed to create virtual environment. & pause & exit /b 1)
)
call .venv\Scripts\activate.bat

echo Installing dependencies (first run takes 1-3 min, internet required)...
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt || (echo Failed to install dependencies. Check the internet connection. & pause & exit /b 1)

echo.
echo Open in browser: http://127.0.0.1:8000
echo Press Ctrl+C to stop the server.
start "" cmd /c "timeout /t 5 >nul & start http://127.0.0.1:8000"
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
pause
