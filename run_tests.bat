@echo off
setlocal

cd /d "%~dp0"

echo Installing test dependencies (pytest, numpy, kivy, kivymd, audio I/O)...
py -3.12 -m pip install -q pytest numpy kivy kivymd soundfile imageio-ffmpeg sounddevice
if errorlevel 1 (
    echo Failed to install dependencies.
    exit /b 1
)

echo.
echo Running OKF test suite...
py -3.12 -m pytest tests -v
set TEST_RESULT=%errorlevel%

echo.
if %TEST_RESULT% equ 0 (
    echo All tests passed.
) else (
    echo Tests FAILED.
)

exit /b %TEST_RESULT%
