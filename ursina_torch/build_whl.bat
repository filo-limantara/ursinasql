@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ===================================================
echo  Building UrsinaSQL Torch (ursina-torch) Binary Wheel
echo ===================================================

if not exist dist mkdir dist

python -m pip wheel . --no-deps -w dist
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Wheel build failed with exit code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo [*] Updating SHA256SUMS.txt...
python -c "import os, hashlib, glob; lines = [f'{hashlib.sha256(open(f, \"rb\").read()).hexdigest()}  {os.path.basename(f)}' for f in sorted(glob.glob('dist/*.whl'))]; open('dist/SHA256SUMS.txt', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')"

echo ===================================================
echo  UrsinaSQL Torch Build Succeeded! Artifacts in dist\
echo ===================================================
type dist\SHA256SUMS.txt
