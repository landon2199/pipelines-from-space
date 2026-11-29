@echo off
rem GEOG 392 Group 10: the GeoAI dashboard (map + "ask the map" panel) at http://127.0.0.1:8392
rem Double-click to start it. Your browser opens the page after about 15 seconds.
rem It is a small local web server: it only works while this window is open, and it uses no CPU while idle.
rem Close this window (or press Ctrl+C) to stop it.
title GEOG 392 GeoAI dashboard - close this window to stop it
rem If Ollama listens elsewhere, its address is read from %USERPROFILE%\.geog392\ollama_host.txt
if not defined OLLAMA_HOST if exist "%USERPROFILE%\.geog392\ollama_host.txt" set /p OLLAMA_HOST=<"%USERPROFILE%\.geog392\ollama_host.txt"
rem Optional: "start_dashboard.bat claude" plans the answers with Claude through Anthropic's API instead of the local model.
rem It needs the internet and the CLAUDE_API_CREDITS_KEY variable; the question and the tool results then go to Anthropic.
if /i "%~1"=="claude" set GEOAI_PROVIDER=claude
cd /d "%~dp0"
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 15; Start-Process 'http://127.0.0.1:8392'"
if not defined GEOG392_PYTHON set "GEOG392_PYTHON=%USERPROFILE%\.geog392\venv\Scripts\python.exe"
"%GEOG392_PYTHON%" ai_dashboard.py
pause
