@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    %PY% -m venv .venv || goto :error
)

echo Installing dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :error
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :error

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo Created .env - add your API keys there, or paste them into the web UI.
)

echo.
echo Done. Start the app with run.bat
exit /b 0

:error
echo.
echo Installation failed. See the messages above.
exit /b 1
