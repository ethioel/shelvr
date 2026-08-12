@echo off
title shelvr - Made by Samuel.K
cd /d "%~dp0"

:: Run the installed shelvr package
python -m shelvr

:: Or if you pip-installed it, just use:
:: shelvr

pause
