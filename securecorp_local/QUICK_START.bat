@echo off
title SecureCorp quick start
cd /d "%~dp0"
echo Creating accounts and loading the company documents, then starting SecureCorp ...
".venv\Scripts\python.exe" scripts\create_users.py
".venv\Scripts\python.exe" scripts\load_sample_data.py
call "%~dp0START.bat"
