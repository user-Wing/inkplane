@echo off
setlocal
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
set "CARGO_TARGET_DIR=%~dp0..\build\gui"
set "SLINT_EMBED_RESOURCES=true"
cargo build --manifest-path "%~dp0Cargo.toml" --locked --release || exit /b 1
copy /Y "%CARGO_TARGET_DIR%\release\inkplane.exe" "%~dp0..\build\InkPlane.exe" >nul || exit /b 1
