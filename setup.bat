@echo off
echo ================================================
echo  LC25000 - Environment Setup Script
echo  Python 3.12 venv + PyTorch CUDA 11.8
echo  RTX 3050
echo ================================================
echo.

:: Check py launcher
py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.12 is not installed.
    echo Installing via winget...
    winget install Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements
)

echo [1/5] Creating Python 3.12 virtual environment...
py -3.12 -m venv venv

echo.
echo [2/5] Upgrading pip inside venv...
venv\Scripts\python.exe -m pip install --upgrade pip

echo.
echo [3/5] Installing PyTorch with CUDA 11.8 (RTX 3050)...
echo       (This may take several minutes - ~2.5 GB download)
venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu118

echo.
echo [4/5] Installing other dependencies...
venv\Scripts\pip.exe install kagglehub Pillow numpy matplotlib seaborn scikit-learn tqdm

echo.
echo [5/5] Verifying installation...
venv\Scripts\python.exe -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

echo.
echo ================================================
echo  Setup complete!
echo.
echo  IMPORTANT - Kaggle API setup (for auto-download):
echo  1. Go to https://www.kaggle.com/settings
echo  2. API section - click "Create New Token"
echo  3. Save kaggle.json to: C:\Users\%USERNAME%\.kaggle\
echo.
echo  To start training, run:  run_training.bat
echo  Or manually:
echo    venv\Scripts\activate
echo    python train.py
echo ================================================
pause
