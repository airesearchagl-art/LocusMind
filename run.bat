@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
  echo .venv was not found.
  echo Run these commands first:
  echo python -m venv .venv
  echo .venv\Scripts\activate
  echo pip install -r requirements.txt
  pause
  exit /b 1
)

call ".venv\Scripts\activate.bat"
streamlit run app.py
