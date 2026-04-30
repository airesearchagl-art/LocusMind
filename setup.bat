@echo off
setlocal
cd /d "%~dp0"

echo [LocusMind] Setup started.

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 or newer and enable PATH.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\activate.bat" (
  echo [LocusMind] Creating virtual environment...
  python -m venv .venv
  if errorlevel 1 (
    echo Failed to create virtual environment.
    pause
    exit /b 1
  )
) else (
  echo [LocusMind] Virtual environment already exists. Skipping creation.
)

call ".venv\Scripts\activate.bat"

echo [LocusMind] Upgrading pip...
python -m pip install --upgrade pip
if errorlevel 1 (
  echo Failed to upgrade pip.
  pause
  exit /b 1
)

echo [LocusMind] Installing requirements...
pip install -r requirements.txt
if errorlevel 1 (
  echo Failed to install requirements.
  pause
  exit /b 1
)

if not exist "run.bat" (
  echo [LocusMind] Generating run.bat...
  python scripts\create_run_bat.py
  if errorlevel 1 (
    echo Failed to generate run.bat.
    pause
    exit /b 1
  )
) else (
  echo [LocusMind] run.bat already exists. Skipping generation.
)

echo [LocusMind] Setup completed.
echo Run .\run.bat to start the app.
pause
