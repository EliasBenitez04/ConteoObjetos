@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo No existe el entorno virtual. Instalar primero las dependencias.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" interfaz.py
if errorlevel 1 pause
