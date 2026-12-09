@echo off
rem Start ClipForge Studio — Spot-the-Difference Edition (separate testable version).
cd /d "%~dp0"
title ClipForge Studio — Spot-the-Difference Edition
if not exist ".venv\Scripts\pythonw.exe" (
  echo ClipForge Studio isn't set up yet. Running setup first...
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
  if not exist ".venv\Scripts\pythonw.exe" (
    echo.
    echo Setup didn't finish. Scroll up to see why, fix it, then run this again.
    pause
    exit /b 1
  )
)
start "" ".venv\Scripts\pythonw.exe" -m studio.spotdiff_app
