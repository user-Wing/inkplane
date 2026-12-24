@echo off
setlocal
pushd "%~dp0" || exit /b 1
call :all
set "result=%ERRORLEVEL%"
popd
exit /b %result%

:all
if exist build\env.cmd call build\env.cmd || exit /b 1
if exist build\neural-env.cmd call build\neural-env.cmd || exit /b 1
call build.cmd || exit /b 1
call uhd\build.cmd || exit /b 1
call tools\build_plane.cmd || exit /b 1
if defined VULKAN_SDK python tools\build_vulkan.py || exit /b 1
if defined JXL_DIR call build.cmd /mini || exit /b 1
python tools\build_neural.py || exit /b 1
call tools\build_hyper.cmd || exit /b 1
python tools\check_devices.py || exit /b 1
python tools\check_progressive.py || exit /b 1
python inkplane.py enc --help >nul || exit /b 1
call build-image.cmd || exit /b 1
call gui\build.cmd || exit /b 1
python tools\stage_dist.py || exit /b 1
exit /b 0
