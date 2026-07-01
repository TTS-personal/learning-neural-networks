@echo off
REM ============================================================
REM  setup_env.bat  --  Create venv and install all dependencies
REM  Run once from the project root: .\setup_env.bat
REM ============================================================

echo [1/4] Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: python not found. Make sure Python 3.9+ is on your PATH.
    pause
    exit /b 1
)

echo [2/4] Activating virtual environment...
call venv\Scripts\activate.bat

echo [3/4] Upgrading pip...
python -m pip install --upgrade pip

echo [4/4] Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo WARNING: Some packages failed. If cupy-cuda12x failed, edit
    echo requirements.txt to match your CUDA version or remove cupy entirely
    echo to run on CPU.
)

echo.
echo ============================================================
echo  Setup complete!
echo  Activate the environment with:  venv\Scripts\activate
echo.
echo  Quick start:
echo    python dataset.py          -- verify dataset loads correctly
echo    python train.py            -- start training (GPU if available)
echo    python test.py             -- evaluate best checkpoint
echo    python synthesizer.py --text "Ẹ káàbọ̀"  -- synthesise speech
echo ============================================================
pause
