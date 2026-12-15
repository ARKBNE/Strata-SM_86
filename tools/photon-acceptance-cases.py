#!/usr/bin/env python3
"""The two Python parts of `tools\photon-acceptance.bat`: the reference's data for condition C, and the port report.

Both run on the interpreter the batch file found, and both write nothing outside the folders they are given:

    python photon-acceptance-cases.py <ROOT> <OUT>            write the three cases into <OUT>\<case>
    python photon-acceptance-cases.py <ROOT> --port 11072     who listens on that port, with each process' command line

Why the data is written here and not by the C++ test's own generator (measured 2026-12-15, this PC): the reference
takes a positional `what` argument, and the Python on this PATH is a WindowsApps launch alias whose script runs
mis-parse it - `photon_hiergen_ref.py gen --out … --width 2048 …` prints the usage and `error: unrecognized
arguments: gen`, so the test's own generator step skips all three cases (`0 failed, 3 skipped`) while
`write_case()` called from here with the same arguments writes all three and the test then reports `0 failed,
0 skipped`.  Both routes are this repository's own code; the batch file runs the one that works and keeps the
`--list` / `selftest` runs of the reference, which do work, so the case table and the reference itself are still
checked rather than pasted.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

CASES = ("ref-q4", "ref-ink", "ref-real-ink")


def ref_module(root: Path):
    """`engine/tests/photon/photon_hiergen_ref.py` imported from its own folder, so `CASES`, `parser()` and
    `write_case()` are the reference's - a copy of the case list here would drift from the one the test reads."""
    folder = Path(root) / "engine" / "tests" / "photon"
    script = folder / "photon_hiergen_ref.py"
    if not script.is_file():
        print("  [X] the reference is not here: " + str(script))
        return None
    sys.path.insert(0, str(folder))
    import photon_hiergen_ref as ref
    return ref


def write_cases(root: Path, out: Path) -> int:
    """Every case of condition C into `<out>\<its own name>`, the way the reference writes them (`gen`)."""
    ref = ref_module(root)
    if ref is None:
        return 1
    parser = ref.parser()
    out = Path(out)
    rc = 0
    for name, args in ref.CASES:
        rc |= ref.write_case(parser, list(args), out / name, 12345, 8, 4)
    return rc


def listeners(port: int) -> list:
    """(pid, address) of the processes listening on `port`: `psutil` when it is installed, `netstat -ano` otherwise.
    Read through `subprocess`, never through a shell pipe - a `|` inside a batch line swallows the redirect after it."""
    try:
        import psutil
        found = [(c.pid, f"{c.laddr.ip}:{c.laddr.port}")
                 for c in psutil.net_connections(kind="inet")
                 if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port and c.pid]
        if found:
            return found
    except (ImportError, OSError, AttributeError):
        pass
    try:
        p = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return []
    out = []
    for line in (p.stdout or "").splitlines():
        f = line.split()
        if len(f) >= 5 and f[0].upper().startswith("TCP") and f[3].upper() == "LISTENING" and f[1].endswith(":" + str(port)):
            out.append((int(f[4]), f[1]))
    return out


def command_line(pid: int) -> str:
    """The command line of a Windows process, or '' when it cannot be read (a process that ended, no access)."""
    try:
        p = subprocess.run(["powershell", "-NoProfile", "-Command",
                            '(Get-CimInstance Win32_Process -Filter "ProcessId=' + str(pid) + '").CommandLine'],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (p.stdout or "").strip()


def port_report(root: Path, port: int) -> int:
    """Who holds `port`, and what that process is.  Read only: nothing here stops or starts anything."""
    found = listeners(port)
    if not found:
        print(f"  nothing listens on port {port} (netstat shows no LISTENING line for it)")
        return 0
    for pid, addr in sorted(set(found)):
        print(f"  {addr}  PID {pid}")
        line = command_line(pid)
        print("      " + (line if line else "the command line could not be read (the process ended, or no access)"))
    print("  the rule: it is stopped by its PID, and only after asking (docs/photon-manual-verification.md 2.0)")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", nargs="?", help="the repository root (the folder with engine\\ and terminal\\)")
    p.add_argument("out", nargs="?", help="where the case folders are written (default <root>\\build\\photon-hier\\scratch\\photon-cases)")
    p.add_argument("--port", type=int, default=0, help="report the process listening on this port instead of writing data")
    a = p.parse_args()
    root = Path(a.root) if a.root else Path.cwd()
    if a.port:
        return port_report(root, a.port)
    out = Path(a.out) if a.out else root / "build" / "photon-hier" / "scratch" / "photon-cases"
    return write_cases(root, out)


if __name__ == "__main__":
    sys.exit(main())