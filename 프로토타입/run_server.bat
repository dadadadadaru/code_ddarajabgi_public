@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0server"
start "" http://localhost:8765/admin
"C:\Users\user\anaconda3\python.exe" app.py
pause
