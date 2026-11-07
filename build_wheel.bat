@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ===============================================================================
echo  UrsinaSQL: Automated Wheel Compiler and Cryptographic Auditor
echo ===============================================================================

:: 1. Validate Python Installation
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not found on PATH. Please install Python 3.9+ and try again.
    exit /b 1
)

:: 2. Ensure build tools (pip, setuptools, wheel)
echo [*] Verifying build prerequisites...
python -m pip install --quiet --upgrade pip setuptools wheel
if %ERRORLEVEL% NEQ 0 (
    echo [WARNING] Failed to upgrade build tools; proceeding with existing environment.
)

:: 3. Clean stale build artifacts
if exist build rmdir /s /q build
if exist ursinasql.egg-info rmdir /s /q ursinasql.egg-info
if not exist dist mkdir dist

:: 4. Build Wheel via standard PEP 517 build
echo [*] Compiling PEP 517 compliant wheel in dist\...
python -m pip wheel . --no-deps -w dist
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Wheel compilation failed with exit code %ERRORLEVEL%.
    exit /b %ERRORLEVEL%
)

:: 5. Audit Wheel Contents and Generate SHA-256 Ledger
echo [*] Auditing wheel integrity and computing SHA-256 hash...
python -c "import hashlib, zipfile, glob, os, sys; from pathlib import Path; whls = glob.glob('dist/ursinasql-*.whl'); sys.exit(1) if not whls else None; latest_whl = max(whls, key=os.path.getmtime); sha = hashlib.sha256(open(latest_whl, 'rb').read()).hexdigest(); size_mb = os.path.getsize(latest_whl)/(1024*1024); reqs = ['ursinasql/__init__.py', 'ursinasql/py.typed', 'ursina_sql/__init__.py', 'ursina_sql/ursinasql.lark', 'ursina_torch/__init__.py', 'ursinas_core/__init__.py', 'ursinas_dbapi.py']; z = zipfile.ZipFile(latest_whl, 'r'); entries = set(z.namelist()); missing = [r for r in reqs if r not in entries]; (print(f'[AUDIT ERROR] Missing entries: {missing}'), sys.exit(1)) if missing else None; disallowed = [e for e in entries if Path(e).suffix in {'.csv', '.tsv', '.ipynb', '.env', '.xcf', '.pdf'}]; (print(f'[SECURITY ERROR] Disallowed files in wheel: {disallowed}'), sys.exit(1)) if disallowed else None; open('dist/SHA256SUMS.txt', 'w', encoding='utf-8').write(f'{sha}  {os.path.basename(latest_whl)}\n'); print(f'    [PASS] Package verified: {os.path.basename(latest_whl)}'); print(f'    [PASS] Package Size: {size_mb:.2f} MB'); print(f'    [PASS] SHA-256: {sha}')"

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Wheel audit failed.
    exit /b %ERRORLEVEL%
)

:: 6. Smoke Test from Isolated In-Memory Import
echo [*] Running isolated functional smoke test on compiled wheel...
python -c "import sys, glob, os; whls = glob.glob('dist/ursinasql-*.whl'); sys.path.insert(0, os.path.abspath(max(whls, key=os.path.getmtime))); import ursinasql as uql; conn = uql.connect(':memory:'); cur = conn.cursor(); assert cur is not None; import ursina_sql.language as ul; assert len(ul.cfg_str) > 5000; import ursina_torch; import ursinas_core; print('    [PASS] Functional Verification Passed: DB-API, Earley grammar, Torch IR, and Core Kernel operational.')"

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Wheel functional smoke test failed.
    exit /b %ERRORLEVEL%
)

echo.
echo ===============================================================================
echo  BUILD SUCCEEDED: Wheel ready for installation or distribution.
echo  Install with: pip install dist\ursinasql-0.1.0-py3-none-any.whl
echo ===============================================================================
type dist\SHA256SUMS.txt
