@echo off
chcp 65001 >nul
rem GPU(RTX 5060)로 서버 실행 — 콘다 환경 ocrgpu (paddlepaddle-gpu). 기존 run_server.bat(CPU)과 같은 서버, 글자 읽기만 GPU
set PYTHONIOENCODING=utf-8
set PATH=C:\Users\user\anaconda3\envs\ocrgpu;C:\Users\user\anaconda3\envs\ocrgpu\Library\bin;%PATH%
cd /d "%~dp0server"
start "" http://localhost:8765/admin
"C:\Users\user\anaconda3\envs\ocrgpu\python.exe" app.py
pause
