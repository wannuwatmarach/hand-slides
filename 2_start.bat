@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\pythonw.exe call 1_install.bat
start "" .venv\Scripts\pythonw.exe launcher.py
