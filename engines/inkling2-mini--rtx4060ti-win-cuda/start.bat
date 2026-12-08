@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>&1

set "APP_DIR=%~dp0"
setlocal EnableDelayedExpansion
set "MODEL_NAME=ink4060-12g-tight.ik4060"
set "MODEL_PATH=%APP_DIR%%MODEL_NAME%"
set "PART_PATH=%MODEL_PATH%.part"

rem Locate executable (portable release ink4060.exe or dev build\ink4060_server.exe)
set "EXE_PATH="
if exist "%APP_DIR%ink4060.exe" set "EXE_PATH=%APP_DIR%ink4060.exe"
if not defined EXE_PATH if exist "%APP_DIR%ink4060_server.exe" set "EXE_PATH=%APP_DIR%ink4060_server.exe"
if not defined EXE_PATH if exist "%APP_DIR%build\ink4060_server.exe" set "EXE_PATH=%APP_DIR%build\ink4060_server.exe"

if not defined EXE_PATH (
    echo [ERROR] Cannot find ink4060.exe in "%APP_DIR%"
    if not defined INK4060_NO_PAUSE pause
    exit /b 1
)

rem Check dev weights folder fallback if not in app_dir
if not exist "%MODEL_PATH%" (
    if exist "%APP_DIR%weights\%MODEL_NAME%" (
        set "MODEL_PATH=%APP_DIR%weights\%MODEL_NAME%"
    )
)

if exist "%MODEL_PATH%" goto :launch_server

echo ============================================================================
echo  ink4060 - 正在下载模型 %MODEL_NAME% ...
echo  Downloading self-contained single-file model to "%APP_DIR%"
echo ============================================================================

if not defined INK4060_HF_REPO set "INK4060_HF_REPO=nolimit/Inkling-2-Mini-Unbound-nv4060ti"
set "URL_HF=https://huggingface.co/%INK4060_HF_REPO%/resolve/main/%MODEL_NAME%"
set "URL_MIRROR=https://hf-mirror.com/%INK4060_HF_REPO%/resolve/main/%MODEL_NAME%"
if defined INK4060_PRIMARY_URL set "URL_HF=%INK4060_PRIMARY_URL%"
if defined INK4060_FALLBACK_URL set "URL_MIRROR=%INK4060_FALLBACK_URL%"

rem Auto-select faster mirror between HuggingFace and hf-mirror.com via native Windows curl.exe
echo [1/3] 正在测速选择最快下载镜像 [HuggingFace vs hf-mirror.com]...
set "T_HF=999.000000"
set "T_MR=999.000000"
for /f "usebackq tokens=1,2" %%A in (`curl.exe -sS -L --range 0-0 --connect-timeout 4 --max-time 6 -o nul -w "%%{http_code} %%{time_total}" "%URL_HF%" 2^>nul`) do (
    if "%%A"=="200" set "T_HF=%%B"
    if "%%A"=="206" set "T_HF=%%B"
)
for /f "usebackq tokens=1,2" %%A in (`curl.exe -sS -L --range 0-0 --connect-timeout 4 --max-time 6 -o nul -w "%%{http_code} %%{time_total}" "%URL_MIRROR%" 2^>nul`) do (
    if "%%A"=="200" set "T_MR=%%B"
    if "%%A"=="206" set "T_MR=%%B"
)

set /a "I_HF=999000000"
set /a "I_MR=999000000"
for /f "tokens=1,2 delims=.," %%X in ("%T_HF%") do (
    set "F_HF=%%Y000000"
    set "F_HF=!F_HF:~0,6!"
    set /a "I_HF=%%X*1000000 + 1!F_HF! - 1000000" 2>nul
)
for /f "tokens=1,2 delims=.," %%X in ("%T_MR%") do (
    set "F_MR=%%Y000000"
    set "F_MR=!F_MR:~0,6!"
    set /a "I_MR=%%X*1000000 + 1!F_MR! - 1000000" 2>nul
)

set "FIRST_URL=%URL_HF%"
set "SECOND_URL=%URL_MIRROR%"
set "FIRST_NAME=HuggingFace"
set "SECOND_NAME=hf-mirror.com"

if !I_MR! LSS !I_HF! (
    set "FIRST_URL=%URL_MIRROR%"
    set "SECOND_URL=%URL_HF%"
    set "FIRST_NAME=hf-mirror.com"
    set "SECOND_NAME=HuggingFace"
)

echo       HuggingFace=%T_HF%s  ^|  hf-mirror.com=%T_MR%s  --^> 优先使用: %FIRST_NAME%
echo.
echo [2/3] 正在下载模型: %MODEL_NAME%
echo       保存位置: %PART_PATH%
echo       支持断点续传；若主镜像中断将自动切换备用镜像继续下载
echo.

curl.exe -L -C - --fail --retry 2 --retry-delay 2 --connect-timeout 15 -o "%PART_PATH%" "%FIRST_URL%"
if errorlevel 1 (
    echo.
    echo [WARN] 主镜像 [%FIRST_NAME%] 下载中断，正在自动切换至 [%SECOND_NAME%] 断点续传...
    curl.exe -L -C - --fail --retry 3 --retry-delay 3 --connect-timeout 15 -o "%PART_PATH%" "%SECOND_URL%"
    if errorlevel 1 (
        echo.
        echo [ERROR] 模型下载失败，请检查网络连接后重新双击 start.bat [已保留 .part 文件可断点续传]。
        if not defined INK4060_NO_PAUSE pause
        exit /b 1
    )
)

rem Optional / automatic SHA-256 verification (reads INK4060_MODEL_SHA256 or SHA256SUMS.txt if present)
set "EXPECT_SHA=%INK4060_MODEL_SHA256%"
if not defined EXPECT_SHA if exist "%APP_DIR%SHA256SUMS.txt" (
    for /f "usebackq tokens=1,2" %%H in ("%APP_DIR%SHA256SUMS.txt") do (
        if /i "%%I"=="%MODEL_NAME%" set "EXPECT_SHA=%%H"
    )
)

if defined EXPECT_SHA (
    echo.
    echo [3/3] 正在校验 SHA-256 完整性...
    set "ACTUAL_SHA="
    for /f "skip=1 tokens=*" %%H in ('certutil -hashfile "%PART_PATH%" SHA256') do (
        if not defined ACTUAL_SHA (
            set "ACTUAL_SHA=%%H"
            set "ACTUAL_SHA=!ACTUAL_SHA: =!"
        )
    )
    if /i not "!ACTUAL_SHA!"=="%EXPECT_SHA%" (
        echo [ERROR] SHA-256 校验失败!
        echo         Expected: %EXPECT_SHA%
        echo         Actual  : !ACTUAL_SHA!
        echo         请删除 "%PART_PATH%" 后重新运行 start.bat。
        if not defined INK4060_NO_PAUSE pause
        exit /b 1
    )
    echo       SHA-256 校验通过: !ACTUAL_SHA!
) else (
    echo [3/3] 下载完成，准备启动服务...
)

move /y "%PART_PATH%" "%MODEL_PATH%" >nul
if errorlevel 1 (
    echo [ERROR] 无法重命名 %PART_PATH% 到 %MODEL_PATH%
    if not defined INK4060_NO_PAUSE pause
    exit /b 1
)

:launch_server
echo.
echo 正在启动 ink4060 本地推理服务 [%MODEL_PATH%]...
"%EXE_PATH%" --model "%MODEL_PATH%" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] ink4060 异常退出 ExitCode=%EXIT_CODE%
    if not defined INK4060_NO_PAUSE pause
)
exit /b %EXIT_CODE%
