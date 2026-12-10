@echo off
title SecureCorp build index
cd /d "%~dp0"
echo Reading the scanned/handwritten images and building the search index (GPU) ...
".venv\Scripts\python.exe" scripts\load_sample_data.py
echo.
echo Index ready. Starting SecureCorp ...
call "%~dp0START.bat"
