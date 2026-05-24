@echo off
echo ================================================
echo  LC25000 - Launch Training (uses venv)
echo  RTX 3050 + CUDA + EfficientNet-B0
echo ================================================
echo.

:: Check venv exists
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found.
    echo Please run setup.bat first to create it.
    pause
    exit /b 1
)

echo [*] Activating Python 3.12 virtual environment...
call venv\Scripts\activate.bat

echo [*] Verifying GPU...
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU only\"}')"

echo.
echo [*] Starting training...
echo.
python train.py

echo.
echo ================================================
echo  Training complete! Check the outputs\ folder.
echo ================================================
pause
