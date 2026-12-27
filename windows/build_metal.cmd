@echo off
rem Usage: windows\build_metal.cmd <jobs> <targets>     for example: windows\build_metal.cmd 8 metal_example_loopback
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d %~dp0..
rem Leave the folder of this build out of the names of source files in error messages.
set "_CL_=/d1trimfile:%CD%\"
cmake --build .build/win -j %1 --target %2 %3 %4 %5 %6 %7 %8 %9
