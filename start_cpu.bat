@echo off
setlocal
cd /d "%~dp0"
if exist ".venv-cpu\Scripts\python.exe" goto install
where py >nul 2>&1
if errorlevel 1 goto plain
py -3.12 -m venv .venv-cpu
if not errorlevel 1 goto install
:plain
python -m venv .venv-cpu || goto fail
:install
set "PY=.venv-cpu\Scripts\python.exe"
if exist .venv-cpu\installed goto launch
"%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto fail
"%PY%" -m pip install -r requirements.txt || goto fail
echo ready >.venv-cpu\installed
:launch
"%PY%" -m lab fetch || goto fail
echo Open http://127.0.0.1:8765 once the server prints its address
"%PY%" -m lab serve --device cpu || goto fail
exit /b
:fail
echo Setup or launch failed. See README.md and the error above.
pause
exit /b 1
