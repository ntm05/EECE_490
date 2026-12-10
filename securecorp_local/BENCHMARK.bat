@echo off
title SecureCorp model benchmark
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Run SETUP.bat first. & pause & exit /b 1)
echo Compares Qwen3 and Qwen3.5 models that fit this GPU on 49 company questions.
echo Missing candidates are downloaded first (2-7 GB each). Press Ctrl+C to cancel.
".venv\Scripts\python.exe" scripts\benchmark_models.py --pull --apply %*
pause
