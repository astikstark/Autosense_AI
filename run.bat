@echo off
setlocal enabledelayedexpansion
title AUTOSENSE AI - Vehicle Health Monitoring Launcher

echo ============================================================
echo   AUTOSENSE AI - Intelligent Vehicle Health Monitoring MVP
echo   [DEMO MODE: Synthetic Telemetry ^& Demonstration ML Model]
echo ============================================================
echo.

cd /d "%~dp0backend"
if errorlevel 1 (
    echo [ERROR] Could not locate backend directory.
    pause
    exit /b 1
)

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not on PATH.
    pause
    exit /b 1
)

echo [1/4] Verifying Python dependencies...
python -c "import fastapi, uvicorn, pydantic, sklearn, pandas, numpy, joblib" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing required Python packages from requirements.txt...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
)

echo [2/4] Checking trained ML model artifact...
if not exist "models\vehicle_model.pkl" (
    echo [INFO] Training RandomForest demonstration model...
    python ml_model.py
    if errorlevel 1 (
        echo [ERROR] Model training failed.
        pause
        exit /b 1
    )
) else (
    echo [OK] Pre-trained model found: backend\models\vehicle_model.pkl
)

if not defined AUTOSENSE_NO_BROWSER (
    echo [3/4] Scheduling browser launch for http://127.0.0.1:8000/dashboard/ ...
    start /b cmd /c "timeout /t 3 /nobreak >nul & start "" http://127.0.0.1:8000/dashboard/"
) else (
    echo [3/4] Browser auto-launch skipped ^(AUTOSENSE_NO_BROWSER set^).
)

echo [4/4] Starting FastAPI server on http://127.0.0.1:8000 ...
echo       - API Status   : http://127.0.0.1:8000/
echo       - Dashboard UI : http://127.0.0.1:8000/dashboard/
echo       - API Docs     : http://127.0.0.1:8000/docs
echo.
echo Press CTRL+C to stop the server.
echo.

python -m uvicorn main:app --host 127.0.0.1 --port 8000
pause
