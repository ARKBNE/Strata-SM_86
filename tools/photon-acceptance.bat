@echo off
rem PHOTON: the checks that need no free graphics card, no download and no stopped server, then the two that do.
rem Section 1 of docs\photon-manual-verification.md is what runs here; section 2 (a card, the 16.4 GiB container,
rem port 11072 stopped) is offered at the end and runs only when its answer is y.
rem Every log and every generated file goes under build\photon-hier\ (owner item 1): nothing is written beside the
rem sources.  The server on 11072 is never stopped by this file - only read, with its PID (section 2.0).
setlocal enabledelayedexpansion
title Strata - PHOTON acceptance
cd /d "%~dp0.."
set "ROOT=%CD%"
set "SCRATCH=%ROOT%\build\photon-hier\scratch"
set "CUDA=%ROOT%\build\photon-hier\scratch\cfg-cuda"
set "CPUI=%ROOT%\build\photon-hier\scratch\cfg-cpu-ink"
if not exist "%SCRATCH%" mkdir "%SCRATCH%"
set "LOG=%SCRATCH%\photon-acceptance.log"
echo  PHOTON acceptance, run from %ROOT%
echo  Every step's own log is under %SCRATCH%\step-N.log and the whole run is copied into %LOG%
echo.
rem ---------------------------------------------------------------------------------------------- the Python
rem `python` on the PATH is a WindowsApps launch alias on this PC: it answers `-c` and `import numpy`, but a script
rem whose argparse takes a positional argument fails with "unrecognized arguments: gen" (measured 2026-12-15).  So
rem the interpreter is named: the .venv START-HERE.bat writes, else the user's Pythons under
rem %LOCALAPPDATA%\Programs\Python (START-HERE.bat's own install target).  Nothing is installed here and nothing
rem needs admin rights.
rem
rem The folder is listed with a plain `dir`, without a wildcard inside quotes: a quoted wildcard path comes back
rem "file not found" through the nested `cmd` of this repository's terminals (measured 2026-12-15, three ways of
rem writing it).  Every candidate is then asked whether it has numpy and the first that does is the one the
rem reference runs on - 3.11 sits next to 3.10 on this PC and has no numpy, so "the newest" alone stops the run on
rem a ModuleNotFoundError.  The answer comes from a file and `errorlevel`, not from a `for /f` over a backtick
rem command: such a `for /f` inside an `if ( ... )` block of a script that another `cmd` started answers with an
rem empty result (measured 2026-12-15, three times), so :pytake writes to a file under build\ and reads it back.
rem The three files it writes (pylist.txt, pyver.txt, pynp.txt) are removed again, and the [X] line names every
rem interpreter it tried.
set "PY="
set "PYVER="
set "PYNP="
set "TRIED="
if exist "%ROOT%\terminal\.venv\Scripts\python.exe" call :pytake "%ROOT%\terminal\.venv\Scripts\python.exe"
if defined PY goto pyok
set "PYDIR=%LOCALAPPDATA%\Programs\Python"
dir /b /a:d "%PYDIR%" 2>nul | sort /r > "%SCRATCH%\pylist.txt"
for /f "usebackq delims=" %%D in ("%SCRATCH%\pylist.txt") do call :pytake "%PYDIR%\%%D\python.exe"
del "%SCRATCH%\pylist.txt" >nul 2>&1
if defined PY goto pyok
echo  [X]  No Python 3.10 or newer with numpy was found.  Tried:!TRIED!
echo       Run START-HERE.bat once: it installs Python and writes terminal\.venv, which pins numpy
echo       (terminal\requirements.txt).  Then run this file again.
echo.
pause
exit /b 1
:pyok
echo  Python !PYVER! with numpy !PYNP!: !PY!
goto pydone
rem ---------------------------------------------------------------------------- one candidate interpreter
rem The one that has numpy wins and stops the search; every candidate that does not is named on the [X] line.
:pytake
set "TRIED=!TRIED! %~1"
rem The version and the numpy version are written to files under build\ and read back below: `for /f` over a
rem backtick command answers with an empty result inside a block of a script another `cmd` started.
"%~1" -X utf8 -c "import sys; print(sys.version.split()[0])" > "%SCRATCH%\pyver.txt" 2>nul
if errorlevel 1 exit /b 1
"%~1" -X utf8 -c "import numpy; print(numpy.__version__)" > "%SCRATCH%\pynp.txt" 2>nul
if errorlevel 1 (
  echo      %~1 has numpy: no - the next one is tried
  exit /b 1
)
for /f "usebackq delims=" %%V in ("%SCRATCH%\pyver.txt") do set "PYVER=%%V"
for /f "usebackq delims=" %%N in ("%SCRATCH%\pynp.txt") do set "PYNP=%%N"
set "PY=%~1"
exit /b 0
:pydone

rem ------------------------------------------------------------------ 1. the checks that need no card, no download
call :run1
call :run2
call :run3
call :run4

rem The C++ tests land at the configure root (measured: ...\cfg-cuda\*_test.exe, not under src\inkling2\).  A tree
rem that is not there is named, and the run carries on with the rest instead of stopping.
set "TREE=%CUDA%"
set "WHICH=with CUDA"
call :tests
if "!TESTS_RC!"=="0" goto testsdone
set "TREE=%CPUI%"
set "WHICH=CPU only"
call :tests
:testsdone

rem ----------------------------------------------------------------------------------------- 2. what a card is for
call :run10
call :run11

echo.
echo  Section 1 of docs\photon-manual-verification.md is what ran above.  Section 2 needs a free card, the
echo  16.4 GiB container and - for 2.2 to 2.6 - the server on 11072 stopped, and is run one item at a time by hand.
echo.
set "GO="
set /p GO="  Download the 16.4 GiB container and start the model now?  (y = START-HERE.bat --setup --family inkling-2-mini --photon <url> --yes)  "
set "RC=0"
if /i not "!GO!"=="y" goto done
echo.
echo  The address is the one docs\photon-investigation.md 2.5 publishes:
echo    https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON/resolve/main/Inkling2-mini-unlock-PHOTON.photon
echo  A different address: answer at the setup run's own model question instead.
echo.
call "%ROOT%\START-HERE.bat" --setup --family inkling-2-mini --photon "https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON/resolve/main/Inkling2-mini-unlock-PHOTON.photon" --yes
set "RC=%ERRORLEVEL%"

:done
echo.
echo  The run of every check is in !LOG!.  What is still open is in docs\photon-manual-verification.md,
echo  section 2 and under "Questions for owner" at the end of that page.
echo.
pause
exit /b %RC%

rem ----------------------------------------------------------------- the four C++ tests of one build tree, if there
rem One build tree: its four test executables and the engine's width comparison.  The tree is passed in `TREE` and
rem `WHICH` by the caller - not as arguments - because a quoted path arrives here with its quotes inside `%~1`
rem (measured 2026-12-15: `call :tests "C:\...\cfg-cuda"` left `TREE` as `"C:\...\cfg-cuda"` with the quote, and the
rem `if exist` under it did not match).  A tree that is not there is named and the run carries on with the rest.
:tests
set "TESTS_RC=1"
if exist "%TREE%\photon_sidecar_test.exe" goto testsrun
echo  [X]  the !WHICH! build tree has no test executables: !TREE!
echo       configure it with -DSTRATA_BUILD_TESTS=ON inside vcvars64.bat (docs\photon-manual-verification.md 0).
exit /b 1
:testsrun
call :run5
call :run6
call :run7
call :run8
if exist "%TREE%\src\inkling2\strata-inkling.exe" if exist "%ROOT%\build\photon-hier\photon_test_bundle.photon" (
  call :run9
) else (
  echo  [X]  9    strata-inkling or the test bundle is missing, so the width comparison is not run.
)
set "TESTS_RC=0"
exit /b 0

rem ------------------------------------------------------------------------- the steps, each one in its own block
rem One block per check: `set "CMD=..."` and `set "ARGS=..."`, then `call :run <n> <what>`.  A step that passed its
rem command and its arguments to one `:run` by argument does not work here: inside a sub-routine a `%~n` expands the
rem argument of the call that MADE the sub-routine, so `shift` never moves it - `call :run 5 ... 6 ...` ran `-X` as
rem the command with the working folder as `-X` (measured 2026-12-15, twice, by two ways of passing the rest).  The
rem command and its arguments are therefore variables, and every one of them is in its own quotes so a path with a
rem space in it survives: `"!CMD!" !ARGS!` on the run line.
:run1
set "CMD=%PY%"
set "ARGS=-X utf8 -m pytest tests\terminal\test_photon_container.py tests\terminal\test_no_acquisition.py -q -p no:cacheprovider"
set "CWD=%ROOT%\terminal"
call :run 1 "the .photon container reader (26 tests, no network)"
exit /b %SRC%

:run2
set "CMD=%PY%"
set "ARGS=-X utf8 "%ROOT%\engine\tests\photon\photon_hiergen_ref.py" gen --list"
set "CWD=%ROOT%"
call :run 2 "the reference's case table (what the parity test reads)"
exit /b %SRC%

:run3
set "CMD=%PY%"
set "ARGS=-X utf8 "%ROOT%\engine\tests\photon\photon_hiergen_ref.py" selftest"
set "CWD=%ROOT%"
call :run 3 "the reference's selftest (both shapes)"
exit /b %SRC%

:run4
set "CMD=%PY%"
set "ARGS="%ROOT%\tools\photon-acceptance-cases.py" "%ROOT%" "%SCRATCH%\photon-cases""
set "CWD=%ROOT%"
call :run 4 "the reference's data for the three cases, under build"
exit /b %SRC%

:run5
set "CMD=%TREE%\photon_sidecar_test.exe"
set "ARGS="
set "CWD=%TREE%"
call :run 5 "photon_sidecar_test (!WHICH!)"
exit /b %SRC%

:run6
set "CMD=%TREE%\ink_photon_adapter_test.exe"
set "ARGS="
set "CWD=%TREE%"
call :run 6 "ink_photon_adapter_test (!WHICH!)"
exit /b %SRC%

:run7
set "CMD=%TREE%\ink_photon_refusals_test.exe"
set "ARGS="
set "CWD=%TREE%"
call :run 7 "ink_photon_refusals_test (!WHICH!)"
exit /b %SRC%

:run8
set "CMD=%TREE%\photon_hiergen_test.exe"
set "ARGS=--out "%TREE%\photon_test" --topk 8"
set "CWD=%TREE%"
call :run 8 "photon_hiergen_test, the three cases of condition C (!WHICH!)"
exit /b %SRC%

:run9
set "CMD=%TREE%\src\inkling2\strata-inkling.exe"
set "ARGS=--photon "%ROOT%\build\photon-hier\photon_test_bundle.photon" --draft off --parallel 1 --selfcheck"
set "CWD=%TREE%"
call :run 9 "strata-inkling --selfcheck on the test bundle: the width comparison (!WHICH!)"
exit /b %SRC%

:run10
set "CMD=nvidia-smi"
set "ARGS=--query-gpu=name,memory.total,memory.used,driver_version --format=csv"
set "CWD=%ROOT%"
call :run 10 "the card (read before anything GPU-side)"
exit /b %SRC%

:run11
set "CMD=%PY%"
set "ARGS="%ROOT%\tools\photon-acceptance-cases.py" "%ROOT%" --port 11072"
set "CWD=%ROOT%"
call :run 11 "port 11072 (read only - nothing here stops it)"
exit /b %SRC%

rem The step itself: `call :run <n> <what>` with `CMD`, `ARGS` and `CWD` set by the caller above.  Its own output
rem goes to build\photon-hier\scratch\step-N.log (owner item 1) and the whole of it is copied into the run's log.
:run
set "STEPLOG=%SCRATCH%\step-%~1.log"
echo.
echo  [%~1] %~2
echo      !CMD! !ARGS!
echo      (working folder !CWD!)
pushd "!CWD!" >nul
"!CMD!" !ARGS! >>"!STEPLOG!" 2>&1
set "SRC=%ERRORLEVEL%"
popd >nul
>>"!LOG!" echo.
>>"!LOG!" echo === [%~1] %~2 - exit !SRC! ===
>>"!LOG!" echo     !CMD! !ARGS!
>>"!LOG!" echo     working folder !CWD!
>>"!LOG!" type "!STEPLOG!"
if "!SRC!"=="0" (echo      ok, exit 0 - the log is !STEPLOG!) else (echo      [X]  exit !SRC! - the log is !STEPLOG!)
exit /b %SRC%

rem The sub-routines above (`:pytake`, `:tests`, `:runN`, `:run`) are reached with `call`.  A stray line here would
rem be read as a command after the last step, so the file ends at `exit /b %RC%` above and nothing follows.
exit /b 0