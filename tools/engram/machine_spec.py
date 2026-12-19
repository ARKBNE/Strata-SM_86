"""The machine-spec detector of the Engramer generator (only used when the user says yes).

Detects: CPU model name, total system RAM (GiB), and the NVIDIA GPU name + VRAM (GiB)
when an NVIDIA card is present.  Facts fall back cleanly to "unknown"/"not detected"
instead of crashing: no psutil, no WMI, no nvidia-smi at all is fine.

Why no psutil: this repo's Python tooling does not carry psutil (no requirements file
names it - checked terminal/requirements-*.txt, tools/ and terminal/tools/), so the
detector stays stdlib-only (`platform`, `os`, `subprocess`) rather than adding a new
dependency to this repo.

Total RAM without psutil, by platform:
  * Windows: ctypes GlobalMemoryStatusEx (stdlib, no extra dependency);
  * Linux: /proc/meminfo (MemTotal);
  * macOS: `sysctl hw.memsize` (bytes) through subprocess.
The CPU name: `platform.processor()` on Windows/Linux (with `platform.machine()` as a
last resort); macOS `sysctl -n machdep.cpu.brand_string`.  The GPU: one line per card
from `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`.
"""
from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

from .extractors import Fact

#: The source label of every fact of this module.
SOURCE = "machine-spec"


def _run(*args: str) -> str:
    """A subprocess that never raises and never hangs: stdout text, "" on any failure.

    Bytes are decoded as UTF-8 with errors="replace" (the console's code page, e.g.
    cp932 on Windows, would raise on a Japanese nvidia-smi output).
    """
    try:
        out = subprocess.run(list(args), capture_output=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    text = out.stdout.decode("utf-8", errors="replace") if out.stdout else ""
    return text.strip() if out.returncode == 0 else ""


def _cpu_name() -> str:
    """The CPU model name, or "" when the platform gives none."""
    name = platform.processor().strip()
    if name:
        return name
    if platform.system() == "Darwin":
        name = _run("sysctl", "-n", "machdep.cpu.brand_string")
        if name:
            return name
    return platform.machine().strip()          # e.g. "AMD64" - weak, but better than nothing


def _ram_gib() -> float | None:
    """Total system RAM in GiB, or None when nothing readable is found."""
    system = platform.system()
    if system == "Windows":
        total = _windows_total_memory()
    elif system == "Linux":
        total = _proc_meminfo_bytes()
    elif system == "Darwin":
        total = _darwin_memsize()
    else:
        total = None
    return round(total / 2**30, 1) if total else None


def _windows_total_memory() -> int | None:
    """GlobalMemoryStatusEx (ctypes, stdlib): dwTotalPhys, bytes."""
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):   # type: ignore[attr-defined]
            return int(stat.ullTotalPhys)
    except Exception:                                                            # noqa: BLE001
        pass
    return None


def _proc_meminfo_bytes() -> int | None:
    """Linux /proc/meminfo: MemTotal in kB -> bytes."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _darwin_memsize() -> int | None:
    """macOS: sysctl hw.memsize (bytes)."""
    text = _run("sysctl", "-n", "hw.memsize")
    try:
        return int(text)
    except ValueError:
        return None


def _gpu_facts() -> list[Fact]:
    """One fact per NVIDIA card (name + VRAM); empty on any machine without nvidia-smi."""
    out = _run("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader")
    if not out:
        return [Fact("machine GPU", "not detected (no NVIDIA card, or no nvidia-smi)", SOURCE)]
    facts: list[Fact] = []
    for i, line in enumerate(out.splitlines()):
        parts = [p.strip() for p in line.split(",", 1)]
        if len(parts) != 2 or not parts[0]:
            continue
        name, vram = parts
        label = f"GPU {i}" if i else "GPU"
        facts.append(Fact(f"machine {label}", f"{name} with {vram} of VRAM", SOURCE))
        if len(facts) >= 4:                      # at most 4 cards: enough, bounded
            break
    return facts


def detect() -> list[Fact]:
    """The machine-spec facts. CPU model, total RAM (GiB), GPU name + VRAM if found.
    Every field falls back to a plain 'unknown'/'not detected' fact - never crashes."""
    facts: list[Fact] = []

    cpu = _cpu_name()
    facts.append(Fact("machine CPU", cpu or "unknown", SOURCE))

    ram = _ram_gib()
    facts.append(Fact("machine RAM", f"{ram} GiB of total system RAM" if ram else "unknown (not detected)", SOURCE))

    facts.extend(_gpu_facts())
    return facts


def os_description() -> str:
    """One line about the OS this ran on (also part of the machine spec)."""
    return f"{platform.system()} {platform.release()} ({platform.machine()})"