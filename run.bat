@echo off
rem Run Adaptive NAD with the project's own Python environment (.venv), whatever Python
rem the terminal has active. Creates .venv and installs requirements.txt the first time.
rem Any options are passed to main.py, e.g.:
rem   run.bat --seed 0 --reuse-pretrain --poison-rate 0.1 --alpha 0.5 --run-name poison10_alpha0.5
setlocal
set "ROOT=%~dp0"
set "VENV=%ROOT%.venv"
set "PY=%VENV%\Scripts\python.exe"

if not exist "%PY%" (
    echo Creating the project environment in .venv ^(one time^) ...
    python -m venv "%VENV%" || (echo Could not create .venv. Install Python 3.9 or newer first. & exit /b 1)
)

"%PY%" -c "import torch, numpy, pandas, sklearn, matplotlib" 2>nul
if errorlevel 1 (
    echo Installing packages from requirements.txt ...
    "%PY%" -m pip install -r "%ROOT%requirements.txt" || exit /b 1
)

cd /d "%ROOT%Original Code"
if not exist DataLoader mkdir DataLoader
if not exist logs mkdir logs
"%PY%" main.py %*
