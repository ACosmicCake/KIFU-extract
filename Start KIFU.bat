@echo off
title KIFU study app
cd /d "%~dp0"

rem Find a Python 3.
set "PY="
for %%P in ("%ProgramData%\Miniconda3\python.exe" "%UserProfile%\miniconda3\python.exe" "%UserProfile%\anaconda3\python.exe") do if not defined PY if exist "%%~P" set PY="%%~P"
if not defined PY where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3.9 or newer is needed. Install it from python.org, then try again.
  pause
  exit /b 1
)

%PY% -c "import fitz, cv2, numpy, pytesseract" >nul 2>nul
if errorlevel 1 (
  echo Installing the packages the app needs. This happens only once.
  %PY% -m pip install -r requirements.txt
  if errorlevel 1 (
    pause
    exit /b 1
  )
)

%PY% app.py
if errorlevel 1 pause
