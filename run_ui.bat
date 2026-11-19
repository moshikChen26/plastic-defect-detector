@echo off
REM ============================================================
REM  Plastic-Plate Defect Detector - one-click launcher (Windows)
REM ============================================================
REM  - Creates a local virtualenv (./.venv) on first run
REM  - Installs all dependencies (CPU torch + flask + sklearn)
REM  - Starts the Flask app on http://localhost:5000
REM ============================================================

setlocal
cd /d "%~dp0"

REM --- 1. Find Python ---------------------------------------------------
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python is not on PATH. Install Python 3.10+ from https://python.org
  echo         and re-run this script.
  pause
  exit /b 1
)

REM --- 2. Create venv on first run --------------------------------------
if not exist ".venv\Scripts\python.exe" (
  echo [setup] Creating virtual environment in .venv ...
  python -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Failed to create venv.
    pause
    exit /b 1
  )
)

REM --- 3. Activate + install deps (idempotent) --------------------------
call ".venv\Scripts\activate.bat"

echo [setup] Installing / verifying dependencies (first run downloads ~250MB of torch) ...
python -m pip install --upgrade pip >nul
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo [ERROR] pip install failed.
  pause
  exit /b 1
)

REM --- 4. Run the app ---------------------------------------------------
echo.
echo ============================================================
echo  Server starting on http://localhost:5000
echo  - First request takes ~3 seconds (backbone warmup)
echo  - Press Ctrl+C in this window to stop the server
echo ============================================================
echo.
python app.py

endlocal
pause
