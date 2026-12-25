@echo off
setlocal
if not defined VSCMD_VER if exist "%~dp0..\..\Shared\env.cmd" call "%~dp0..\..\Shared\env.cmd" || exit /b 1
if not exist "%~dp0..\build" mkdir "%~dp0..\build"
pushd "%~dp0..\build" || exit /b 1
cl /nologo /std:c++17 /O2 /EHsc /MT /LD /utf-8 ^
  /I"..\IPL15-baseline\official\LIC-HPCM\src\entropy_models\entropy_coders\unbounded_rans\third_party\ryg_rans" ^
  "..\IPL17-d3d12\native\hyper.cpp" "..\IPL17-d3d12\native\local.cpp" /Fe:ipl-hyper.dll
set "STATUS=%ERRORLEVEL%"
popd
exit /b %STATUS%
