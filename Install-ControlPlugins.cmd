@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0delivery\bootstrap.ps1" %*
set "control_exit=%errorlevel%"
if "%~1"=="" pause
exit /b %control_exit%
