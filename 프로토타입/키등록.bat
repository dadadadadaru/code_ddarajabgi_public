@echo off
chcp 65001 >nul
echo ============================================
echo  LLM 키 등록 (Google Gemini 무료 등급)
echo ============================================
echo  1. https://aistudio.google.com/apikey 에서 [API 키 만들기]
echo  2. 만든 키를 복사해 아래에 붙여넣고 Enter (마우스 오른쪽 클릭 = 붙여넣기)
echo  * 키는 이 PC 사용자 환경변수 GOOGLE_API_KEY 에만 저장됩니다. 채팅·문서에 붙이지 마세요.
echo.
set "KEY="
set /p KEY=키: 
if "%KEY%"=="" (echo 입력이 없어 취소했습니다.& pause & exit /b)
setx GOOGLE_API_KEY "%KEY%" >nul
set "KEY="
cls
echo 등록했습니다. 켜져 있는 서버 창을 닫고 run_server.bat 을 다시 실행하세요.
echo 운영 화면 위쪽 표시가 "LLM 교정: gemini-..." 로 바뀌면 사용 중입니다.
echo 키를 지우려면: 명령 프롬프트에서  reg delete HKCU\Environment /v GOOGLE_API_KEY /f
pause
