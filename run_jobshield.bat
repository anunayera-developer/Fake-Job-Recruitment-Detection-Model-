@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "PYTHON=%CD%\.venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python was not found. Install Python or create the project .venv first.
        pause
        exit /b 1
    )
    set "PYTHON=python"
)

set "PORT=8000"
:find_port
"%PYTHON%" -c "import socket,sys; s=socket.socket(); s.bind(('127.0.0.1', int(sys.argv[1]))); s.close()" %PORT% >nul 2>nul
if not errorlevel 1 goto port_found
set /a PORT+=1
if %PORT% GTR 8010 goto no_port
goto find_port

:port_found
echo Starting JobShield at http://127.0.0.1:%PORT%
"%PYTHON%" -m uvicorn backend.app:app --host 127.0.0.1 --port %PORT% --reload
if errorlevel 1 (
    echo JobShield stopped with an error. Check that dependencies are installed.
    pause
    exit /b 1
)

endlocal
exit /b 0

:no_port
echo No available port found between 8000 and 8010.
    pause
    exit /b 1