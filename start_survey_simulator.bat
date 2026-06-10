@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Survey Simulator Launcher

set "LOG=%CD%\launcher.log"
echo ================================================== > "%LOG%"
echo Survey Simulator launcher started at %DATE% %TIME% >> "%LOG%"
echo Working directory: %CD% >> "%LOG%"

echo.
echo Survey Simulator
echo ==================================================
echo Launcher details are saved to:
echo %LOG%
echo.

if exist ".venv\Scripts\python.exe" goto :venv_ready

if /I "%~1"=="--quick" (
    echo The private environment has not been created yet.
    echo Please run start_survey_simulator.bat without --quick first.
    goto :failed
)

echo [1/4] Looking for Python 3...
set "PYTHON_CMD="

where py.exe >nul 2>&1
if not errorlevel 1 (
    py -3 --version >> "%LOG%" 2>&1
    if not errorlevel 1 set "PYTHON_CMD=py -3"
)

if not defined PYTHON_CMD (
    where python.exe >nul 2>&1
    if not errorlevel 1 (
        python --version >> "%LOG%" 2>&1
        if not errorlevel 1 set "PYTHON_CMD=python"
    )
)

if not defined PYTHON_CMD (
    if exist "F:\MiniConda3\python.exe" set "PYTHON_CMD=F:\MiniConda3\python.exe"
)

if not defined PYTHON_CMD (
    echo Python 3 could not be found.
    echo Install Python 3.10 or newer from https://www.python.org/downloads/
    echo During installation, select "Add Python to PATH".
    goto :failed
)

echo Found Python: %PYTHON_CMD%
echo Python command: %PYTHON_CMD% >> "%LOG%"

echo [2/4] Creating the private environment...
%PYTHON_CMD% -m venv ".venv" >> "%LOG%" 2>&1
if errorlevel 1 (
    echo Could not create the private environment.
    goto :failed
)

:venv_ready
echo [3/4] Checking required packages...
".venv\Scripts\python.exe" -c "import streamlit, pandas, numpy, scipy, sklearn, statsmodels, openpyxl" >nul 2>&1
if not errorlevel 1 goto :start_app

echo [3/4] Installing or checking required packages...
".venv\Scripts\python.exe" -m pip install -r requirements.txt >> "%LOG%" 2>&1
if errorlevel 1 (
    echo Package installation failed. Check the internet connection.
    goto :failed
)

:start_app
echo [4/4] Starting the visual interface...
echo A browser window should open automatically.
echo If it does not open, visit http://localhost:8501
echo Keep this window open while using the simulator.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless=false --server.showEmailPrompt=false --browser.gatherUsageStats=false >> "%LOG%" 2>&1
if errorlevel 1 (
    echo The visual interface stopped because of an error.
    goto :failed
)
goto :end

:failed
echo.
echo Startup failed. The final log lines are:
echo --------------------------------------------------
powershell -NoProfile -Command "if (Test-Path -LiteralPath '%LOG%') { Get-Content -LiteralPath '%LOG%' -Tail 20 }"
echo --------------------------------------------------
echo Send launcher.log when asking for help.
pause
exit /b 1

:end
endlocal
