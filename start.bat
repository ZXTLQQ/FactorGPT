@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================================
echo  FactorGPT 2.0 quick start
echo ============================================================

where py >nul 2>nul
if errorlevel 1 goto try_python
py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if errorlevel 1 goto try_python
set "PYTHON_CMD=py -3"
goto python_found

:try_python
where python >nul 2>nul
if errorlevel 1 goto no_python
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if errorlevel 1 goto no_python
set "PYTHON_CMD=python"

:python_found
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment in .venv ...
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 goto failed
)

set "VENV_PY=%CD%\.venv\Scripts\python.exe"

echo [2/3] Installing runtime dependencies ...
"%VENV_PY%" -m pip install --disable-pip-version-check -U pip
if errorlevel 1 goto failed
"%VENV_PY%" -m pip install --disable-pip-version-check -e .
if errorlevel 1 goto failed

set "EXPERIMENT_ID=synthetic_demo_%RANDOM%"
echo [3/3] Running offline synthetic demo: %EXPERIMENT_ID% ...
"%VENV_PY%" -m factorgpt demo --config config.yaml --output runs --experiment-id "%EXPERIMENT_ID%"
if errorlevel 1 goto failed

echo.
echo Demo finished. Artifacts are under runs\%EXPERIMENT_ID%.
if /i not "%FACTORGPT_NO_PAUSE%"=="1" pause
endlocal
exit /b 0

:no_python
echo.
echo ERROR: Python 3.11 or newer was not found.
echo Install Python from https://www.python.org/downloads/ and run this file again.
goto failed

:failed
echo.
echo FactorGPT quick start failed. See the messages above for details.
if /i not "%FACTORGPT_NO_PAUSE%"=="1" pause
endlocal
exit /b 1
