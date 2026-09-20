@echo off
setlocal
cd /d "%~dp0"
python run_full_analysis.py --n-iter 100
if errorlevel 1 exit /b %errorlevel%
endlocal
