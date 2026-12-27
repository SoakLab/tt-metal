@echo off
rem Sets up the build of TT-Metalium and its C++ examples, without ttnn, in .build\win.
rem Usage: windows\configure_metal.cmd <python.exe> [more cmake options]
if "%~1"=="" (echo Usage: windows\configure_metal.cmd ^<python.exe^> [more cmake options]& exit /b 1)
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d %~dp0..
set "PY=%~1"
set "PY=%PY:\=/%"
set "BOOST="
for /f "usebackq delims=" %%b in (`call "%~1" windows\get_boost.py`) do set "BOOST=%%b"
if not defined BOOST exit /b 1
cmake --preset windows -G Ninja -A "" -B .build/win -DCMAKE_BUILD_TYPE=Release -DWITH_PYTHON_BINDINGS=OFF -DTT_METAL_BUILD_TTNN=OFF "-DPython3_EXECUTABLE=%PY%" -DTT_SKIP_HW_TOOLCHAIN=OFF "-DTT_SFPI_ROOT=%CD:\=/%/runtime/sfpi" "-DCPM_Boost_SOURCE=%BOOST%" %2 %3 %4 %5 %6 %7 %8 %9
