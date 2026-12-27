@echo off
rem Sets up the build of ttnn with its Python module, in .build\ttnn. TT-Train goes into the same module.
rem Usage: windows\configure_ttnn.cmd <python.exe> [more cmake options]
if "%~1"=="" (echo Usage: windows\configure_ttnn.cmd ^<python.exe^> [more cmake options]& exit /b 1)
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d %~dp0..
set PYTHONUTF8=1
set "PY=%~1"
set "PY=%PY:\=/%"
set "BOOST="
for /f "usebackq delims=" %%b in (`call "%~1" windows\get_boost.py`) do set "BOOST=%%b"
if not defined BOOST exit /b 1
cmake --preset windows -G Ninja -A "" -B .build/ttnn -DCMAKE_BUILD_TYPE=Release -DBUILD_PROGRAMMING_EXAMPLES=OFF "-DPython3_EXECUTABLE=%PY%" "-DPython_EXECUTABLE=%PY%" -DTT_SKIP_HW_TOOLCHAIN=OFF "-DTT_SFPI_ROOT=%CD:\=/%/runtime/sfpi" "-DCPM_Boost_SOURCE=%BOOST%" -DBUILD_TT_TRAIN=ON -DTTML_BUILD_EXAMPLES=OFF -DTTML_DOWNLOAD_DATA=OFF %2 %3 %4 %5 %6 %7 %8 %9
