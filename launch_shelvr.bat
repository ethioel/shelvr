@echo off
title shelvr - Made by Samuel.K
cd /d "%~dp0"

:: Tell Python where the src/ folder is
set PYTHONPATH=%~dp0src

:: Run the module
python -m shelvr

pause
