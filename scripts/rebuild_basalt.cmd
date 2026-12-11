@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cmake --build C:\qwen4-basalt\src\build --target basalt -j 12
if errorlevel 1 exit /b %errorlevel%
if exist C:\qwen4-basalt\src\build\basalt.exe copy /Y C:\qwen4-basalt\src\build\basalt.exe C:\qwen4-basalt\src\bin\basalt.exe
dir C:\qwen4-basalt\src\bin\basalt.exe
