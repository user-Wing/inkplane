@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not defined JXL_DIR if exist build\env.cmd call build\env.cmd || exit /b 1
if defined JXL_DIR (
  cl /nologo /O2 /EHsc /std:c++17 /MT /utf-8 /I"%JXL_DIR%\include" src\ipl_jxl.cpp /Fo:build\ipl_jxl.obj ^
    /Fe:build\ipl-jxl.exe /link /LIBPATH:"%JXL_DIR%\lib" jxl.lib jxl_cms.lib jxl_threads.lib ^
    hwy.lib brotlidec.lib brotlicommon.lib || exit /b 1
)
set "PY=build\image-env\Scripts\python.exe"
if not exist "%PY%" python -m venv build\image-env || exit /b 1
"%PY%" -c "import numpy, PyInstaller" 2>nul || "%PY%" -m pip install --only-binary=:all: numpy==2.5.5 pyinstaller==6.22.3 || exit /b 1
"%PY%" -c "import onnxruntime" 2>nul || "%PY%" -m pip install --only-binary=:all: onnxruntime-directml==1.24.4 || exit /b 1
"%PY%" -m PyInstaller --noconfirm --clean --onedir --name ipl-image --contents-directory image-runtime --workpath build\image-work --specpath build --distpath build\image-dist ^
  --collect-binaries onnxruntime --add-data "%CD%\uhd\r5.onnx;uhd" ^
  --add-data "%CD%\uhd\r5-fp16.onnx;uhd" ^
  --add-data "%CD%\uhd\fused.onnx;uhd" ^
  --add-data "%CD%\build\image-env\Lib\site-packages\onnxruntime\LICENSE;onnxruntime" ^
  --add-data "%CD%\build\image-env\Lib\site-packages\onnxruntime\ThirdPartyNotices.txt;onnxruntime" ipl_image.py || exit /b 1
copy /Y "build\image-dist\ipl-image\ipl-image.exe" "build\ipl-image.exe" >nul || exit /b 1
xcopy /I /Y /E /Q "build\image-dist\ipl-image\image-runtime" "build\image-runtime" || exit /b 1
build\ipl-image.exe -h >nul || exit /b 1
popd
exit /b 0
