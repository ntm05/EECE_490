@echo off
title SecureCorp doctor
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo SecureCorp is not installed yet. Run SETUP.bat first. & pause & exit /b 1)
".venv\Scripts\python.exe" scripts\doctor.py
pause
