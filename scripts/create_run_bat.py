from __future__ import annotations

from pathlib import Path


RUN_BAT = """@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\\Scripts\\activate.bat" (
  echo .venv was not found.
  echo Run these commands first:
  echo python -m venv .venv
  echo .venv\\Scripts\\activate
  echo pip install -r requirements.txt
  pause
  exit /b 1
)

call ".venv\\Scripts\\activate.bat"
streamlit run app.py
"""


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    run_bat_path = project_root / "run.bat"
    run_bat_path.write_text(RUN_BAT, encoding="utf-8")
    print(f"created: {run_bat_path}")


if __name__ == "__main__":
    main()
