@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================================
echo  FactorGPT 2.0 read-only dashboard
echo ============================================================

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
    goto python_found
)

where python >nul 2>nul
if errorlevel 1 goto no_python
set "PYTHON_EXE=python"

:python_found
if not exist "runs" (
    echo ERROR: The runs directory was not found.
    echo Run start.bat first to create a demo experiment.
    goto failed
)

if not defined FACTORGPT_DASHBOARD_PORT set "FACTORGPT_DASHBOARD_PORT=8765"
set "BROWSER_ARGS="
if /i "%FACTORGPT_NO_BROWSER%"=="1" set "BROWSER_ARGS=--no-browser"
set "PYTHONPATH=%CD%\src"

echo Dashboard URL: http://127.0.0.1:%FACTORGPT_DASHBOARD_PORT%/
echo Press Ctrl+C to stop the server.
"%PYTHON_EXE%" -m factorgpt dashboard --runs runs --host 127.0.0.1 --port %FACTORGPT_DASHBOARD_PORT% %BROWSER_ARGS%
if errorlevel 1 goto failed

endlocal
exit /b 0

:no_python
echo.
echo ERROR: Python 3.11 or newer was not found.
echo Install Python or run start.bat to create the project environment.
goto failed

:failed
echo.
echo FactorGPT dashboard failed. See the messages above for details.
if /i not "%FACTORGPT_NO_PAUSE%"=="1" pause
endlocal
exit /b 1
