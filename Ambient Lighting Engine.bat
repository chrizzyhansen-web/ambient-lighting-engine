@echo off
setlocal
title Ambient Lighting Engine Updater

set "APP_HOME=%LOCALAPPDATA%\AmbientLightingEngine"
set "APP_DIR=%APP_HOME%\program"
set "DATA_DIR=%APP_HOME%\data"
set "LOCAL_SOURCE=%~dp0."
set "UPDATE_ID=%RANDOM%-%RANDOM%"
set "ZIP_FILE=%TEMP%\ambient-lighting-engine-%UPDATE_ID%.zip"
set "STAGE_DIR=%TEMP%\ambient-lighting-engine-%UPDATE_ID%"
set "REPO_DIR=%STAGE_DIR%\ambient-lighting-engine-main"
set "REPO_URL=https://github.com/chrizzyhansen-web/ambient-lighting-engine/archive/refs/heads/main.zip"

if not exist "%APP_DIR%" mkdir "%APP_DIR%"
if not exist "%DATA_DIR%" mkdir "%DATA_DIR%"

rem Keep settings and song plans outside the replaceable app files.
for %%F in (config.json song_lighting_cache.json.gz track_plans.json.gz track_plans.json) do (
    if not exist "%DATA_DIR%\%%F" if exist "%~dp0data\%%F" copy /y "%~dp0data\%%F" "%DATA_DIR%\%%F" >nul
    if not exist "%DATA_DIR%\%%F" if exist "%~dp0%%F" copy /y "%~dp0%%F" "%DATA_DIR%\%%F" >nul
)

rem Seed an unversioned managed folder from this complete local source copy.
rem This keeps newer local files usable while GitHub is still behind.
if not exist "%APP_DIR%\VERSION.txt" if exist "%~dp0VERSION.txt" (
    echo Installing the app files already in this folder...
    robocopy "%LOCAL_SOURCE%" "%APP_DIR%" /E /NFL /NDL /NJH /NJS /NP /XD .git __pycache__ tests data /XF config.json song_lighting_cache.json.gz track_plans.json.gz track_plans.json
    if errorlevel 8 (
        echo Could not copy the app files.
        pause
        exit /b 1
    )
)

py -3 --version >nul 2>&1
if errorlevel 1 (
    echo Python 3 is needed to run Ambient Lighting Engine.
    echo Install it from https://www.python.org/downloads/ and select "Add python.exe to PATH".
    pause
    exit /b 1
)

echo Checking GitHub for the latest version...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $stage=[IO.Path]::GetFullPath('%STAGE_DIR%'); $temp=[IO.Path]::GetFullPath($env:TEMP).TrimEnd('\') + '\'; if (!$stage.StartsWith($temp,[StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe temporary update path' }; Invoke-WebRequest -Uri '%REPO_URL%' -OutFile '%ZIP_FILE%'; Expand-Archive -LiteralPath '%ZIP_FILE%' -DestinationPath $stage -Force"
if errorlevel 1 (
    echo Could not download or unpack the latest version.
    if not exist "%APP_DIR%\app\webapp.py" (
        echo Check your internet connection and try again.
        pause
        exit /b 1
    )
    choice /C YN /M "Start the version already installed on this computer"
    if errorlevel 2 exit /b 1
    goto use_existing
)

if not exist "%REPO_DIR%\app\webapp.py" (
    echo The downloaded files did not look like the app. Nothing was updated.
    pause
    exit /b 1
)

if not exist "%REPO_DIR%\VERSION.txt" (
    echo GitHub does not have the version marker yet; keeping the installed files to avoid a downgrade.
    goto discard_update
)

if exist "%APP_DIR%\VERSION.txt" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$remote=[version](Get-Content -Raw '%REPO_DIR%\VERSION.txt'); $installed=[version](Get-Content -Raw '%APP_DIR%\VERSION.txt'); if ($remote -gt $installed) { exit 0 } else { exit 1 }"
    if errorlevel 1 (
        echo GitHub has no newer version; keeping the installed files.
        goto discard_update
    )
)

robocopy "%REPO_DIR%" "%APP_DIR%" /E /NFL /NDL /NJH /NJS /NP /XD .git __pycache__ tests data /XF config.json song_lighting_cache.json.gz track_plans.json.gz track_plans.json
if errorlevel 8 (
    echo Could not update the app files.
    pause
    exit /b 1
)

:discard_update
powershell -NoProfile -ExecutionPolicy Bypass -Command "$stage=[IO.Path]::GetFullPath('%STAGE_DIR%'); $temp=[IO.Path]::GetFullPath($env:TEMP).TrimEnd('\') + '\'; if ($stage.StartsWith($temp,[StringComparison]::OrdinalIgnoreCase)) { Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue }"

:use_existing
echo Installing or updating required packages...
py -3 -m pip install --disable-pip-version-check -r "%APP_DIR%\requirements.txt"
if errorlevel 1 (
    echo Package installation failed. Check the message above, then run this file again.
    pause
    exit /b 1
)

del /q "%ZIP_FILE%" >nul 2>&1
set "AMBIENT_LIGHTING_DATA_DIR=%DATA_DIR%"
cd /d "%APP_DIR%"
echo Starting Ambient Lighting Engine. Leave this window open while you use it.
py -3 app\webapp.py
pause
