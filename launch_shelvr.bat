@echo off
title shelvr - Made by Samuel.K
cd /d "%~dp0"

:: Activate virtual environment if it exists
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

set PYTHONPATH=%~dp0src
python -m shelvr
pause
