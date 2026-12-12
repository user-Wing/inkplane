@echo off
setlocal
rem Run after build.cmd for shader headers, SIMD objects and zlib.
for %%i in ("%~dp0..") do set "ROOT=%%~fi"
set "SRC=%ROOT%\src"
set "OUT=%ROOT%\build"
if not defined ZLIB_DIR set "ZLIB_DIR=%ROOT%\zlib"
if not exist "%SRC%\inkz.lib" (
  echo [build] Run build.cmd before build_plane.cmd.
  exit /b 1
)
set "LINALG="
if defined INK_AGILITY set LINALG=/DINK_LINALG /I"%INK_AGILITY%\include"
set "VK_SOURCE="
set "VK_LINK="
if not defined VULKAN_LIB if defined VULKAN_SDK set "VULKAN_LIB=%VULKAN_SDK%\Lib\vulkan-1.lib"
if defined VULKAN_LIB (
  set VK_SOURCE=/DIPL_VK_BACKEND /I"%OUT%" /I"%VULKAN_SDK%\Include" "%SRC%\lossless_vulkan.cpp"
  set VK_LINK="%VULKAN_LIB%" /DELAYLOAD:vulkan-1.dll
)
rem The mini build overwrites direct3d.obj and lossless_vulkan.obj without activity.
if not exist "%OUT%\plane" mkdir "%OUT%\plane"
pushd "%OUT%\plane" || exit /b 1
cl /nologo /O2 /Ob3 /fp:precise /EHsc /std:c++17 /MT /utf-8 /arch:AVX2 /I"%ZLIB_DIR%" %LINALG% %VK_SOURCE% ^
  "%SRC%\ipl_plane.cpp" "%SRC%\activity.cpp" "%SRC%\direct3d.cpp" "%SRC%\inverse_avx512.obj" "%SRC%\quant512.obj" ^
  /Fe:"%OUT%\ipl-plane.exe" /link d3d11.lib d3d12.lib dxgi.lib delayimp.lib ^
  /DELAYLOAD:d3d11.dll /DELAYLOAD:d3d12.dll /DELAYLOAD:dxgi.dll %VK_LINK% "%SRC%\inkz.lib"
set "STATUS=%ERRORLEVEL%"
popd
exit /b %STATUS%
