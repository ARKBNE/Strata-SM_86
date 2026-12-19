@echo off
REM Rebuild the CPU check preset (engine/build/cpu-check) after the MSVC environment.
REM
REM Usage:  _build_cpu.bat
REM
REM The preset `python tools/check` uses for the CPU half; this wrapper only runs
REM vcvars64 and `cmake --build` on it, so a change can be compiled without the
REM whole check. Configure it once with:
REM   cmake -S engine -B engine/build/cpu-check -G Ninja -DSTRATA_ENABLE_CUDA=OFF ...
setlocal
cd /d "%~dp0"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cmake --build engine/build/cpu-check 2>&1
endlocal
