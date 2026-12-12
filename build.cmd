@echo off
setlocal
rem ==========================================================================
rem  InkPlane - native static-image codec build (no neural coding, no weights)
rem  Builds build\ink-d3d.exe (encoder + decoder) from src\ + zlib\.
rem
rem  Requirements (run inside "x64 Native Tools Command Prompt for VS",
rem  or a shell where vcvars64 has been called):
rem    - Visual Studio 2022/2026 Build Tools with the C++ x64 toolset
rem      (cl.exe, lib.exe), Windows SDK (fxc.exe)
rem    - Uses .\zlib\ by default. Set ZLIB_DIR to use another zlib checkout.
rem
rem  Usage:  build.cmd            (expects zlib sources in .\zlib)
rem          build.cmd /noverify  (skip the self-test binary)
rem ==========================================================================

set ROOT=%~dp0
if not defined ZLIB_DIR set "ZLIB_DIR=%ROOT%zlib"
set OUT=%ROOT%build
set SRC=%ROOT%src
set Z=%ZLIB_DIR%

if not exist "%Z%\zlib.h" (
  echo [build] ERROR: zlib.h not found in "%Z%". Set ZLIB_DIR to a zlib source checkout.
  exit /b 1
)
if not exist "%OUT%" mkdir "%OUT%"

pushd "%SRC%" || exit /b 1
call :build %1
set "BUILD_STATUS=%ERRORLEVEL%"
popd
exit /b %BUILD_STATUS%

:build
echo [build] zlib
cl /nologo /O2 /MT /c "%Z%\adler32.c" "%Z%\crc32.c" "%Z%\deflate.c" "%Z%\trees.c" "%Z%\zutil.c" "%Z%\compress.c" "%Z%\inflate.c" "%Z%\inftrees.c" "%Z%\inffast.c" "%Z%\uncompr.c" || exit /b 1
lib /nologo /OUT:inkz.lib adler32.obj crc32.obj deflate.obj trees.obj zutil.obj compress.obj inflate.obj inftrees.obj inffast.obj uncompr.obj || exit /b 1

echo [build] shaders (fxc)
fxc /nologo /O3 /Ges /T cs_5_0 /E main /Fh viewport_shader.h /Vn viewportShader viewport.hlsl || exit /b 1
fxc /nologo /O3 /Ges /T cs_5_0 /E main /Fh activity_shader.h /Vn activityShader activity.hlsl || exit /b 1
fxc /nologo /O3 /Ges /T cs_5_0 /E main /Fh fine_shader.h /Vn fineShader fine.hlsl || exit /b 1

for %%i in (lift classify gather reweight gram reduceGram emit waveAvg activityMap tokens) do (
  fxc /nologo /O3 /T cs_5_0 /E %%i /D %%i_ENTRY /Fh %%i_shader.h /Vn %%iShader lossless.hlsl || exit /b 1
)

for %%i in (lift gather) do (
  fxc /nologo /O3 /T cs_5_0 /E %%i /D %%i_ENTRY /D DIRECT_UPLOAD_11 /Fh %%i11_shader.h /Vn %%i11Shader lossless.hlsl || exit /b 1
)

echo [build] SIMD kernels
cl /nologo /O2 /Ob3 /fp:precise /EHsc /std:c++17 /MT /utf-8 /I"%Z%" /arch:AVX512 /c inverse_avx512.cpp quant512.cpp || exit /b 1
cl /nologo /O2 /Ob3 /fp:precise /EHsc /std:c++17 /MT /utf-8 /I"%Z%" /arch:AVX2 /c activity.cpp direct3d.cpp || exit /b 1

echo [build] link ink-d3d.exe
cl /nologo /O2 /Ob3 /fp:precise /EHsc /std:c++17 /MT /utf-8 /I"%Z%" /arch:AVX2 ink_speed.cpp inverse_avx512.obj quant512.obj activity.obj direct3d.obj /Fe:"%OUT%\ink-d3d.exe" /link d3d11.lib d3d12.lib dxgi.lib delayimp.lib /DELAYLOAD:d3d11.dll /DELAYLOAD:d3d12.dll /DELAYLOAD:dxgi.dll inkz.lib || exit /b 1

if /i "%~1"=="/noverify" goto done
echo [build] verify.exe
cl /nologo /O2 /Ob3 /fp:precise /EHsc /std:c++17 /MT /utf-8 /I"%Z%" /arch:AVX2 verify.cpp quant512.obj activity.obj direct3d.obj /Fe:"%OUT%\verify.exe" /link d3d11.lib d3d12.lib dxgi.lib delayimp.lib /DELAYLOAD:d3d11.dll /DELAYLOAD:d3d12.dll /DELAYLOAD:dxgi.dll || exit /b 1

:done
echo [build] OK -^> %OUT%\ink-d3d.exe
exit /b 0
