@echo off
setlocal
rem ==========================================================================
rem  InkPlane - native static-image codec build (no external weights)
rem  Builds build\ink-d3d.exe (encoder + decoder) from src\ + zlib\.
rem
rem  Requirements (run inside "x64 Native Tools Command Prompt for VS",
rem  or a shell where vcvars64 has been called):
rem    - Visual Studio 2022/2026 Build Tools with the C++ x64 toolset
rem      (cl.exe, lib.exe), Windows SDK (fxc.exe)
rem    - Optional LinAlg: INK_AGILITY = Agility SDK build\native (1.621+).
rem      Set INK_DXC to dxc.exe (SM 6.10), INK_HLSL to the include root for dx/linalg.h.
rem    - Optional Vulkan: set VULKAN_SDK with glslc.exe and vulkan-1.lib.
rem    - Uses .\zlib\ by default. Set ZLIB_DIR to use another zlib checkout.
rem
rem  Usage:  build.cmd            (expects zlib sources in .\zlib)
rem          build.cmd /noverify  (skip the self-test binary)
rem          build.cmd /mini      (standalone Windows image encoder, set JXL_DIR)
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
if /i "%~1"=="/mini" goto lossless_shaders
fxc /nologo /O3 /Ges /T cs_5_0 /E main /Fh viewport_shader.h /Vn viewportShader viewport.hlsl || exit /b 1
fxc /nologo /O3 /Ges /T cs_5_0 /E main /Fh activity_shader.h /Vn activityShader activity.hlsl || exit /b 1
fxc /nologo /O3 /Ges /T cs_5_0 /E main /Fh fine_shader.h /Vn fineShader fine.hlsl || exit /b 1
fxc /nologo /O3 /Ges /T cs_5_0 /E main /Fh oriented_fit_shader.h /Vn orientedFitShader oriented_fit.hlsl || exit /b 1
fxc /nologo /O3 /Ges /T cs_5_0 /E reduce /Fh oriented_reduce_shader.h /Vn orientedReduceShader oriented_fit.hlsl || exit /b 1

:lossless_shaders
for %%i in (lift classify gather reweight gram reduceGram emit waveAvg activityMap tokens) do (
  fxc /nologo /O3 /T cs_5_0 /E %%i /D %%i_ENTRY /Fh %%i_shader.h /Vn %%iShader lossless.hlsl || exit /b 1
)

for %%i in (lift gather) do (
  fxc /nologo /O3 /T cs_5_0 /E %%i /D %%i_ENTRY /D DIRECT_UPLOAD_11 /Fh %%i11_shader.h /Vn %%i11Shader lossless.hlsl || exit /b 1
)

for %%i in (mmForward mmLoss mmBackward mmAdam) do (
  fxc /nologo /O3 /T cs_5_0 /E %%i /Fh %%i_shader.h /Vn %%iShader mmax.hlsl || exit /b 1
)

set "LINALG="
if defined INK_AGILITY (
  echo [build] optional D3D12 LinAlg
  if not exist "%OUT%\agility" mkdir "%OUT%\agility"
  copy /y "%INK_AGILITY%\bin\x64\D3D12Core.dll" "%OUT%\agility\" >nul || exit /b 1
  for %%i in (gramMatrix reducePacked) do (
    "%INK_DXC%" -I "%INK_HLSL%" -T cs_6_10 -E %%i -HV 2021 -O3 -enable-16bit-types -Fh %%i_shader.h -Vn %%iShader lossless_matrix.hlsl || exit /b 1
  )
  set LINALG=/DINK_LINALG /I"%INK_AGILITY%\include"
  if /i not "%~1"=="/mini" "%INK_DXC%" -I "%INK_HLSL%" -T cs_6_10 -E main -HV 2021 -O3 -enable-16bit-types -Fh intra_matrix_shader.h -Vn intraMatrixShader intra_matrix.hlsl || exit /b 1
)

set "VK_SOURCE="
set "VK_LINK="
if not defined VULKAN_LIB if defined VULKAN_SDK set "VULKAN_LIB=%VULKAN_SDK%\Lib\vulkan-1.lib"
if defined VULKAN_LIB (
  python "%ROOT%tools\build_vulkan.py" --shaders-only || exit /b 1
  set VK_SOURCE=/DIPL_VK_BACKEND /I"%OUT%" /I"%VULKAN_SDK%\Include" lossless_vulkan.cpp
  set VK_LINK="%VULKAN_LIB%" /DELAYLOAD:vulkan-1.dll
)

if /i "%~1"=="/mini" goto mini
echo [build] SIMD kernels
cl /nologo /O2 /Ob3 /fp:precise /EHsc /std:c++17 /MT /utf-8 /I"%Z%" /arch:AVX512 /c inverse_avx512.cpp quant512.cpp || exit /b 1
cl /nologo /O2 /Ob3 /fp:precise /EHsc /std:c++17 /MT /utf-8 /I"%Z%" /arch:AVX2 %LINALG% /c activity.cpp direct3d.cpp || exit /b 1

echo [build] link ink-d3d.exe
cl /nologo /O2 /Ob3 /fp:precise /EHsc /std:c++17 /MT /utf-8 /I"%Z%" /arch:AVX2 %VK_SOURCE% ink_speed.cpp inverse_avx512.obj quant512.obj activity.obj direct3d.obj /Fe:"%OUT%\ink-d3d.exe" /link d3d11.lib d3d12.lib dxgi.lib delayimp.lib /DELAYLOAD:d3d11.dll /DELAYLOAD:d3d12.dll /DELAYLOAD:dxgi.dll %VK_LINK% inkz.lib || exit /b 1

if /i "%~1"=="/noverify" goto done
echo [build] verify.exe
cl /nologo /O2 /Ob3 /fp:precise /EHsc /std:c++17 /MT /utf-8 /I"%Z%" /arch:AVX2 verify.cpp quant512.obj activity.obj direct3d.obj /Fe:"%OUT%\verify.exe" /link d3d11.lib d3d12.lib dxgi.lib delayimp.lib /DELAYLOAD:d3d11.dll /DELAYLOAD:d3d12.dll /DELAYLOAD:dxgi.dll || exit /b 1

:done
echo [build] OK -^> %OUT%\ink-d3d.exe
exit /b 0

:mini
if not exist "%JXL_DIR%\include\jxl\decode.h" (
  echo [build] Set JXL_DIR to the x64-windows-static libjxl directory.
  exit /b 1
)
if not defined JPEG_ROOT if exist "%ROOT%..\InkPlane-Lossless\build\jpeg\jpeg-static.lib" set "JPEG_ROOT=%ROOT%..\InkPlane-Lossless\build"
set "JPEG_SOURCE="
set "JPEG_LINK="
if not defined JPEG_ROOT set "JPEG_ROOT=%OUT%"
if exist "%JPEG_ROOT%\jpeg\jpeg-static.lib" (
  set JPEG_SOURCE=/DIPL_JPEG /I"%JPEG_ROOT%\jpeg" /I"%JPEG_ROOT%\jpeg-src\src" jpeg_input.cpp
  set JPEG_LINK="%JPEG_ROOT%\jpeg\jpeg-static.lib"
  copy /y "%JPEG_ROOT%\jpeg-src\README.ijg" "%OUT%\README.ijg" >nul || exit /b 1
  copy /y "%JPEG_ROOT%\jpeg-src\LICENSE.md" "%OUT%\jpeg-LICENSE.md" >nul || exit /b 1
)
echo [build] standalone ipl.exe
cl /nologo /O2 /Ob3 /Gy /Gw /fp:precise /EHsc /std:c++17 /MT /utf-8 /DIPL_MINI %LINALG% ^
  /I"%Z%" /I"%JXL_DIR%\include" %VK_SOURCE% %JPEG_SOURCE% ipl_cli.cpp ipl_input.cpp direct3d.cpp ^
  /Fe:"%OUT%\ipl.exe" /link /OPT:REF /OPT:ICF /LIBPATH:"%JXL_DIR%\lib" ^
  %JPEG_LINK% jxl.lib jxl_cms.lib jxl_threads.lib hwy.lib brotlidec.lib brotlicommon.lib inkz.lib ^
  windowscodecs.lib ole32.lib d3d11.lib d3d12.lib dxgi.lib delayimp.lib ^
  /DELAYLOAD:d3d11.dll /DELAYLOAD:d3d12.dll /DELAYLOAD:dxgi.dll %VK_LINK% || exit /b 1
exit /b 0
