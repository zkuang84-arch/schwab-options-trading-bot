@echo off
rem Renew the Charles Schwab API token from Windows.
rem Double-click this file, or run it from a terminal yourself (not through an AI agent).
rem The token is written to the shared Google Drive folder, so the Mac picks it up too.
"%~dp0venv\Scripts\python.exe" "%~dp0login_schwab.py"
echo.
pause
