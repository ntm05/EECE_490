@echo off
title SecureCorp demo rehearsal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Run SETUP.bat first. & pause & exit /b 1)
powershell -NoProfile -Command "try { Invoke-RestMethod http://127.0.0.1:11434/api/version -TimeoutSec 2 | Out-Null } catch { Start-Process ollama serve -WindowStyle Hidden; Start-Sleep 5 }"
".venv\Scripts\python.exe" scripts\rehearse.py
pause
