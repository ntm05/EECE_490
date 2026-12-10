@echo off
title SecureCorp finish setup
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\finish_setup.py
pause
