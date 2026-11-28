@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto error
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip || goto error
choice /C CG /M "C = CPU, G = NVIDIA CUDA 12.8"
if errorlevel 2 goto gpu
"%PY%" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu || goto error
goto deps
:gpu
"%PY%" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 || goto error
:deps
"%PY%" -m pip install -r requirements.txt || goto error
"%PY%" laboratorio.py info || goto error
echo Instalacion finalizada.
exit /b 0
:error
echo Error de instalacion. Revisar Python 3.12, Internet y controlador NVIDIA.
exit /b 1
