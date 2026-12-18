@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
pushd "%~dp0.." || exit /b 1
".venv\Scripts\dlfm.exe" --launcher
set "rc=%errorlevel%"
popd
if not "%rc%"=="0" pause
exit /b %rc%
