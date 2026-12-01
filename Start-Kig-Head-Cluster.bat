@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" "main.py" %*
) else (
  echo Run Install-CPU.bat or Install-NVIDIA.bat first.
  exit /b 1
)
set "result=%errorlevel%"
exit /b %result%
