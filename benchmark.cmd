@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "DEVICE=cpu"
set "SIZE=0.5B"
if /i "%~1"=="xpu" set "DEVICE=xpu"
if /i "%~2"=="1.5B" set "SIZE=1.5B"
if not "%~1"=="" if /i not "%~1"=="%DEVICE%" goto usage
if not "%~2"=="" if /i not "%~2"=="%SIZE%" goto usage
if not "%~3"=="" goto usage
set "ENV_DIR=.venv-%DEVICE%"
set "PY=%ENV_DIR%\Scripts\python.exe"
set "HF_HUB_DISABLE_TELEMETRY=1"
if exist "%PY%" goto install
py -3.12 -V >nul 2>&1
if errorlevel 1 goto python311
py -3.12 -m venv "%ENV_DIR%" || exit /b 1
goto install
:python311
py -3.11 -V >nul 2>&1
if errorlevel 1 (
  echo Install 64-bit Python 3.12 or 3.11 with the Windows Python launcher first.
  exit /b 1
)
py -3.11 -m venv "%ENV_DIR%" || exit /b 1
:install
"%PY%" -m pip install --disable-pip-version-check torch==2.11.0 --index-url https://download.pytorch.org/whl/%DEVICE% || exit /b 1
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt || exit /b 1
"%PY%" pilot.py gain --benchmark --device %DEVICE% --size %SIZE%
exit /b %errorlevel%
:usage
echo Usage: benchmark.cmd [cpu or xpu] [0.5B or 1.5B]
exit /b 2
