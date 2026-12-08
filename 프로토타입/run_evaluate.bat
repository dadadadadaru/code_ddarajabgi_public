@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0server"
rem Drag a notebook onto this file, or double-click and drop the file into the window.
"C:\Users\user\anaconda3\python.exe" evaluate.py %*
if not errorlevel 1 start "" "%~dp0server\data"
pause
