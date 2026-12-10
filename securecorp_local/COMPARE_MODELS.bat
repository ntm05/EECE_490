@echo off
title SecureCorp - compare Qwen models on this laptop
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Run SETUP.bat first. & pause & exit /b 1)
echo Compares Qwen3-1.7B (fully on the GPU) with Qwen3.5-4B (split GPU+CPU) on the company test questions.
".venv\Scripts\python.exe" scripts\benchmark_models.py --pull --quick --models qwen3:1.7b qwen3.5:4b
pause
