@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=build\image-env\Scripts\python.exe"
if not exist "%PY%" python -m venv build\image-env || exit /b 1
"%PY%" -c "import numpy, PyInstaller" 2>nul || "%PY%" -m pip install --only-binary=:all: numpy==2.5.5 pyinstaller==6.22.3 || exit /b 1
"%PY%" -m PyInstaller --noconfirm --clean --onedir --name ipl-image --contents-directory image-runtime --workpath build\image-work --specpath build --distpath build\image-dist ipl_image.py || exit /b 1
copy /Y "build\image-dist\ipl-image\ipl-image.exe" "build\ipl-image.exe" >nul || exit /b 1
xcopy /I /Y /E /Q "build\image-dist\ipl-image\image-runtime" "build\image-runtime" || exit /b 1
build\ipl-image.exe -h >nul || exit /b 1
popd
exit /b 0
