@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install.ps1" -Flavor cpu
set "result=%errorlevel%"
pause
exit /b %result%
