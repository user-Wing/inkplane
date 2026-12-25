@echo off
setlocal
pushd "%~dp0.." || exit /b 1
call :all
set "rc=%errorlevel%"
popd
exit /b %rc%

:all
set "ROOT=%CD%"
if not defined ZLIB_DIR set "ZLIB_DIR=%ROOT%\zlib"
if not exist src\inkz.lib call build.cmd /noverify || exit /b 1
set "CLFLAGS=/nologo /O2 /Ob3 /fp:precise /EHsc /std:c++17 /MT /utf-8"
set "LIBS=d3d11.lib d3d12.lib dxgi.lib delayimp.lib /DELAYLOAD:d3d11.dll /DELAYLOAD:d3d12.dll /DELAYLOAD:dxgi.dll"
for %%v in (ties pipe) do (
  if not exist "build\%%v" mkdir "build\%%v" || exit /b 1
  for %%d in (src uhd\common uhd\%%v) do for %%e in (inc cpp h hpp hlsl def cu cuh) do (
    if exist "%%d\*.%%e" copy /y "%%d\*.%%e" "build\%%v\" >nul || exit /b 1
  )
)
cd build\ties
call :flags || exit /b 1
cl %CLFLAGS% /arch:AVX2 /I"%ZLIB_DIR%" /DIPL_MH1 /DIPL_B2 /DIPL_B3 /DIPL_INHERIT ink_speed.cpp activity.cpp direct3d.cpp inverse_avx512.obj quant512.obj /Fe:..\ipl-ties.exe /link %LIBS% ..\..\src\inkz.lib || exit /b 1
cl %CLFLAGS% /arch:AVX2 /D_CRT_SECURE_NO_WARNINGS restore_edge.cpp /Fe:..\ipl-edge.exe || exit /b 1
cd ..\pipe
pushd "%ROOT%\uhd\pipe" || exit /b 1
rc /nologo /fo "%ROOT%\build\pipe\prior.res" prior.rc || exit /b 1
popd
call :flags || exit /b 1
fxc /nologo /O3 /Ges /T cs_5_0 /E main /Fh oriented_fit_shader.h /Vn orientedFitShader oriented_fit.hlsl || exit /b 1
fxc /nologo /O3 /Ges /T cs_5_0 /E reduce /Fh oriented_reduce_shader.h /Vn orientedReduceShader oriented_fit.hlsl || exit /b 1
set "LINALG="
if defined INK_AGILITY (
  if not exist ..\agility mkdir ..\agility
  copy /y "%INK_AGILITY%\bin\x64\D3D12Core.dll" ..\agility\ >nul || exit /b 1
  set LINALG=/DINK_LINALG /I"%INK_AGILITY%\include"
  "%INK_DXC%" -I "%INK_HLSL%" -T cs_6_10 -E main -HV 2021 -O3 -enable-16bit-types -Fh intra_matrix_shader.h -Vn intraMatrixShader intra_matrix.hlsl || exit /b 1
)
set "VK="
set "VKLIB="
if defined GLSLC (
  python -B "%ROOT%\uhd\shaders.py" || exit /b 1
  lib /nologo /machine:x64 /def:activity_vk.def /out:activity_vk.lib || exit /b 1
  set VK=/DIPL_VK_BACKEND /I"%VULKAN_SDK%\Include" activity_vk.cpp
  set "VKLIB=activity_vk.lib /DELAYLOAD:vulkan-1.dll"
)
if defined INK_NVCC "%INK_NVCC%" -O3 -cubin -arch=sm_89 -std=c++17 pipe.cu -o ..\ipl-pipe.cubin || exit /b 1
if defined INK_ORT_INCLUDE (
  for %%e in (patchY patchUV compose horizontal finish offsets pack) do (
    fxc /nologo /O3 /Ges /T cs_5_0 /E %%e /Fh r5_%%e.h /Vn r5_%%e r5.hlsl || exit /b 1
  )
  cl %CLFLAGS% /I"%INK_ORT_INCLUDE%" /LD r5.cpp /Fe:..\ipl-r5.dll /link d3d12.lib || exit /b 1
)
cl %CLFLAGS% /arch:AVX2 /I"%ZLIB_DIR%" %LINALG% %VK% ink_speed.cpp pipe.cpp asset.cpp prior.res activity.cpp direct3d.cpp inverse_avx512.obj quant512.obj /Fe:..\ipl-pipe.exe /link %VKLIB% %LIBS% ..\..\src\inkz.lib || exit /b 1
exit /b 0

:flags
fxc /nologo /O3 /Ges /T cs_5_0 /E main /Fh viewport_shader.h /Vn viewportShader viewport.hlsl || exit /b 1
fxc /nologo /O3 /Ges /T cs_5_0 /E main /Fh activity_shader.h /Vn activityShader activity.hlsl || exit /b 1
fxc /nologo /O3 /Ges /T cs_5_0 /E main /Fh fine_shader.h /Vn fineShader fine.hlsl || exit /b 1
cl %CLFLAGS% /I"%ZLIB_DIR%" /arch:AVX512 /c inverse_avx512.cpp quant512.cpp || exit /b 1
exit /b 0
