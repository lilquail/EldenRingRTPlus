@echo off
setlocal
set "build=%~dp0build\quick-start"
if not exist "%build%\CMakeCache.txt" (
    cmake -S "%~dp0tools\quick_start" -B "%build%" -G "Visual Studio 17 2022" -A x64 || goto failed
)
cmake --build "%build%" --config Release || goto failed
if /i "%~1"=="-Scene" (
    pwsh -NoProfile -File "%~dp0tools\rt_scene.ps1" %* || goto failed
    exit /b 0
)
if "%~1"=="" (
    me3 launch --online=false --auto-detect -p "%~dp0tools\quick-launch-clean.me3" || goto failed
) else (
    me3 launch --online=false -g eldenring -p "%~1" --native "%build%\Release\EldenRingQuickStart.dll" || goto failed
)
exit /b 0

:failed
pause
exit /b 1
