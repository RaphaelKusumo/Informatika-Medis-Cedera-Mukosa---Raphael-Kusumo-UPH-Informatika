@echo off
echo ===================================================
echo Endoscopy DCR Pipeline - Windows Setup Script
echo ===================================================

:: Check if Python is installed and accessible
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not added to your PATH!
    echo Please install Python 3.10 or 3.11 and check the "Add Python to PATH" box.
    pause
    exit /b
)

echo [1/3] Creating virtual environment (.venv)...
python -m venv .venv

echo [2/3] Activating virtual environment and upgrading pip...
call .venv\Scripts\activate
python -m pip install --upgrade pip

echo [3/3] Installing dependencies...
echo - Installing PyTorch with CUDA 12.1 support for YOLO...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo - Installing all other pipeline dependencies...
echo Note: If 'hdbscan' fails, please make sure you installed Microsoft C++ Build Tools!
pip install ultralytics opencv-python pyyaml pandas numpy scikit-learn umap-learn hdbscan flask matplotlib tensorflow

echo ===================================================
echo [SUCCESS] Setup Complete!
echo To start working, always run: .venv\Scripts\activate
echo ===================================================
pause