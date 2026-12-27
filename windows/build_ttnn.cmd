@echo off
rem Builds ttnn and puts its Python module in place. Usage: windows\build_ttnn.cmd [jobs, 8 if left out]
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d %~dp0..
set PYTHONUTF8=1
rem Leave the folder of this build out of the names of source files in error messages.
set "_CL_=/d1trimfile:%CD%\"
set "JOBS=%~1"
if "%JOBS%"=="" set JOBS=8
rem Ninja reads the list of headers from the messages of cl.exe. In UTF-8 (chcp 65001) it does not know the translated
rem ones, and a changed header would no longer build anything again. So use the code page of the system.
for /f "tokens=3" %%c in ('reg query HKLM\SYSTEM\CurrentControlSet\Control\Nls\CodePage /v OEMCP') do chcp %%c >nul
rem Some object files have paths of more than 260 characters. A drive letter for this folder makes them short enough.
if exist T:\ if not exist T:\.build\ttnn\build.ninja echo Drive T: is in use by something else.& exit /b 1
if not exist T:\ subst T: "%CD%"
start "" /b /wait /low ninja -C T:/.build/ttnn -j %JOBS% ttnn
set "RESULT=%errorlevel%"
subst T: /d
if not "%RESULT%"=="0" exit /b %RESULT%
copy /y .build\ttnn\ttnn\_ttnn.dll ttnn\ttnn\_ttnn.pyd >nul && echo BUILD OK
