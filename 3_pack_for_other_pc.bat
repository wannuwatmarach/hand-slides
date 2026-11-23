@echo off
cd /d "%~dp0"
echo Packing Hand Slides (code + data + trained model, without .venv)...
set "OUT=%USERPROFILE%\Desktop\hand_slides_portable.zip"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$src=(Get-Location).Path; $tmp=Join-Path $env:TEMP 'hand_slides_pack'; if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }; $dst=Join-Path $tmp 'hand_slides'; robocopy $src $dst /E /XD .venv __pycache__ /XF settings.local.json /NFL /NDL /NJH /NJS /NP | Out-Null; Compress-Archive -Path $dst -DestinationPath $env:OUT -Force; Remove-Item $tmp -Recurse -Force"
if exist "%OUT%" (
    echo.
    echo Done: %OUT%
    echo On the other computer: unzip, double-click 1_install.bat, then 2_start.bat
) else (
    echo Packing failed.
)
pause
