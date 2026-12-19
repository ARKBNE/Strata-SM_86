@echo off
REM Launch the Engramer repo-memory generator (tools/engram/main.py).
REM
REM Usage:
REM   engram_build.bat <local-repo-path> [--tokenizer PATH_OR_HF_ID] [--include-machine-spec|--no-machine-spec] [--out DIR]
REM
REM   <local-repo-path>  an already-cloned git repository (a local path, never a URL)
REM   --tokenizer        a local path or a Hugging Face model id (default: thinkingmachines/Inkling-2-Mini)
REM   --include-machine-spec / --no-machine-spec   include or skip this machine's CPU/RAM/GPU facts
REM
REM Example:
REM   engram_build.bat C:\Users\owner\Documents\GitHub\komga-Lite

setlocal
set "SCRIPT_DIR=%~dp0"
if not defined PYTHON (set "PYTHON=python")
"%PYTHON%" "%SCRIPT_DIR%tools\engram\main.py" %*
endlocal