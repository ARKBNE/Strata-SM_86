"""`strata components add-build FOLDER` (#5114): an engine built on this computer (`./setup --build`) as an engine package of its own.

The released engines are signed packages from the feed; a PC they cannot run on (a CPU without AVX, #5114) can build its own. This turns such a
build folder into a package beside the others: the entrypoint must run (`strata --version` within ADD_TIMEOUT_S; an engine that dies, for example
with an illegal instruction, is refused with that reason), its family (backend) and card architectures come from its BUILD.json (or --backend),
a family this PC cannot run is refused, the files are copied into <components>/engine/<version>-<platform>-<backend>-local/ with a manifest
that lists every file's SHA-256 and says "local": true and no signature. It becomes the engine in use by the person's own choice (the same
switch as `strata components use`). A local package is never picked by itself: only while it is the chosen one (engine_component.resolve).
`strata components use newest` goes back to the released engines and `strata components remove <folder>` deletes it.
STRATA_REQUIRE_SIGNED_COMPONENTS=1 refuses it like any unsigned package. Nothing is downloaded and nothing outside the components folder changes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from strata_control import engine_component as ec
from strata_control.targets import backend_supported, host_platform

ADD_TIMEOUT_S = 10.0
LOCAL_SUFFIX = "-local"
#: the files a build folder contributes: the entrypoint, its runtime libraries beside it, the picture readers, its build record
_LIB = re.compile(r"\.(so(\.\d+)*|dll|dylib)$", re.IGNORECASE)
_HELPERS = ("strata-vision", "strata-vision.exe", "strata-vision-hip", "strata-vision-hip.exe", "strata-vision-sycl", "strata-vision-sycl.exe")


class AddBuildError(ValueError):
    def __init__(self, message: str, exit_code: int = 2):
        super().__init__(message)
        self.exit_code = exit_code


#: The programs a build folder can hold as its entrypoint: the Strata engine, and the program of one model shape
#: (`strata-inkling` of the Inkling-2-Mini shape, the other names of strata_control/shape_engine.py).  The first name
#: that is on the disk wins, so a folder that holds more than one still gives the Strata engine.
_ENTRYPOINTS = ("strata", "strata-inkling", "strata-hy4", "strata-ling32", "strata-q4-lite")


def entrypoint_name(folder: Path, target: str | None = None) -> str | None:
    """The name of the engine program in a build folder (`strata`, `strata-inkling`, ...), without the platform's
    suffix; None when it holds none.  A shape's own program is looked for as well as the Strata one, because a PHOTON
    container runs on the engine of its own shape (terminal/setup.py `install_inkling2`, owner 2026-12-16)."""
    suffix = ".exe" if (target or host_platform()).startswith("windows") else ""
    for name in _ENTRYPOINTS:
        if (folder / (name + suffix)).is_file():
            return name
    return None


def _entrypoint(folder: Path) -> Path:
    name = entrypoint_name(folder)
    if name:
        return folder / (name + (".exe" if os.name == "nt" else ""))
    raise AddBuildError(f"{folder} has no engine program (strata{'.exe' if os.name == 'nt' else ''}): give the folder `./setup --build` wrote it to", 2)


def _version_of(exe: Path, folder: Path, build: dict | None = None) -> str:
    from strata_control.childenv import quiet_crash_env
    env = quiet_crash_env(dict(os.environ))               # a Strata program: no debugger dialog or backtrace on a crash (childenv)
    var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
    env[var] = str(folder) + os.pathsep + env.get(var, "")
    try:
        done = subprocess.run([str(exe), "--version"], capture_output=True, text=True, errors="replace", timeout=ADD_TIMEOUT_S, env=env, cwd=str(folder),
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise AddBuildError(f"the engine did not answer `--version` within {ADD_TIMEOUT_S:g} seconds, so it was not added", 5) from None
    except OSError as exc:
        raise AddBuildError(f"the engine could not be run ({exc}), so it was not added", 5) from None
    if done.returncode != 0:
        why = ""
        if done.returncode < 0 and -done.returncode == getattr(signal, "SIGILL", 4):
            why = "it stopped on an instruction this processor does not have (built for another CPU)"
        elif os.name == "nt" and done.returncode & 0xFFFFFFFF == 0xC000001D:
            why = "it stopped on an instruction this processor does not have (built for another CPU)"
        else:
            tail = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or [f"exit code {done.returncode}"]
            why = f"`--version` failed: {tail[0][:200]}"
        raise AddBuildError(f"the engine does not run on this computer: {why}. It was not added.", 5)
    text = f"{done.stdout}\n{done.stderr}"
    m = re.search(r"\b(\d+\.\d+\.\d+(?:\.\d+)?)\b", text)
    if m:
        return m.group(1)
    # A build of this source names no version of its own (`--version` of a local `strata-inkling` says only its name).
    # The BUILD.json `./setup --build` writes beside the program is asked instead, and its version is kept as it is
    # written there: a package of a model shape must not be given the version of another package of the same shape
    # (terminal/setup.py `photon_engine_package`, owner 2026-12-16).
    declared = str((build or {}).get("version") or "").strip()
    if declared:
        return declared
    raise AddBuildError("the engine answered `--version` without a version number, so it was not added", 5)


def _build_record(folder: Path) -> dict:
    try:
        data = json.loads((folder / "BUILD.json").read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def backend_of(build: dict) -> str | None:
    """The engine family a BUILD.json describes: its "backend", else the toolkit it names (cuda / hip / rocm / sycl / metal)."""
    value = str(build.get("backend") or "").strip().lower()
    if value:
        return {"rocm": "hip", "amd": "hip", "nvidia": "cuda", "intel": "sycl"}.get(value, value)
    for key, family in (("cuda", "cuda"), ("hip", "hip"), ("rocm", "hip"), ("sycl", "sycl"), ("oneapi", "sycl"), ("metal", "metal")):
        if build.get(key):
            return family
    return None


def archs_of(build: dict, backend: str) -> list[str]:
    out = []
    value = build.get("archs") or []
    # The Linux CUDA packages write ONE string ("60;61;70"); a string used to be walked character by character.
    for item in (re.split(r"[;,\s]+", value) if isinstance(value, str) else value):
        text = str(item).strip()
        if backend == "cuda" and text.isdigit():
            out.append(f"sm_{text}")
        elif text:
            out.append(text)
    return out


def _files(folder: Path, exe: Path) -> list[Path]:
    """What a build folder is packed with: the program, and what the folder itself holds of the libraries and the
    helpers (`_LIB`, `_HELPERS`) and the `BUILD.json`."""
    picked = [exe]
    for path in sorted(folder.iterdir()):
        if path == exe or not path.is_file():
            continue
        if _LIB.search(path.name) or path.name in _HELPERS or path.name == "BUILD.json":
            picked.append(path)
    return picked


def _packed(folder: Path, exe: Path, shape: str, root: Path, family: str) -> list[Path]:
    """`_files()` of the build folder, with the libraries of the installed packages of `shape` added: a build folder
    holds the program and none of what it was linked against, and a package with no DLL beside it does not start
    (owner, 2026-12-16, item 2).  A library the folder has itself stays the folder's own; one it does not have is
    taken from the first package of that shape and backend that holds it."""
    picked = _files(folder, exe)
    have = {p.name for p in picked}
    for item in _installed(root, shape):
        if family and item.backend and item.backend != family:
            continue
        for path in sorted(item.root.iterdir()):
            if path.is_file() and _LIB.search(path.name) and path.name not in have:
                picked.append(path)
                have.add(path.name)
    return picked


def _installed(root: Path, shape: str) -> list:
    """The readable packages of `shape` in the component folder `root` (`add_build` writes them there): the folders
    `engine/` of `root` holds that read as that shape's own engine component, oldest first, and none when it holds
    none.  `shape_engine.installed` takes the components folder and not a shape's own folder, and `add_build` is
    given either (it re-points `root` for a shape), so the packages are read here from what is on the disk."""
    from strata_control import shape_engine as SE
    if not shape or not SE.valid(shape):
        return []
    folder = Path(root) / "engine"
    found: list = []
    try:
        entries = sorted(item for item in folder.iterdir() if item.is_dir() and not item.name.startswith("."))
    except OSError:
        return []
    for entry in entries[:64]:
        try:
            found.append(ec.read_manifest(entry, SE.component_id(shape)))
        except (ec.ComponentProblem, OSError, ValueError):
            continue
    return sorted(found, key=lambda item: (ec._version_key(item.version), item.root.name))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def add_build(root: Path, folder: Path, *, backend: str | None = None, detected: str | None = None,
              component: str | None = None, shape: str | None = None) -> dict:
    """Copy the build in `folder` into the components folder `root` as a local, unsigned package; returns {"folder", "version", "backend", "archs",
    "files", "bytes"}. Nothing is switched here (the caller chooses it with the same switch as `strata components use`). AddBuildError: refused,
    nothing written.

    `component` / `shape`: the package is of one model shape and not of the Strata engine (`component:strata-inkling`,
    shape `inkling2`), so it is written with that component's id and `shape` member and into that shape's own folder
    (strata_control/shape_engine.py `root`).  A PHOTON container runs on such an engine, and the released packages of
    the other models are not touched (terminal/setup.py, owner 2026-12-16).  Without them this is the Strata engine,
    as before.  The package is packed with the libraries of the packages already installed of that shape, because a
    build folder holds the program and none of the DLLs it was linked against (`_packed`)."""
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise AddBuildError(f"{folder} is not a folder", 2)
    exe = _entrypoint(folder)
    build = _build_record(folder)
    from strata_control import shape_engine as SE
    if component or shape:
        shape = shape or (SE.shape_of_component(component) if component else None)
        if shape is None or not SE.valid(shape):
            raise AddBuildError(f"{shape or component} is not a model shape, so it has no engine package of its own", 2)
        component = component or SE.component_id(shape)
        if SE.component_id(shape) != component:
            raise AddBuildError(f"{component} is not the component of the shape {shape}", 2)
        root = SE.root(shape, Path(root))
    else:
        component = ec.COMPONENT_ID
        shape = ""
    family = (backend or backend_of(build) or "").strip().lower()
    if not family:
        raise AddBuildError("the build does not say which kind of graphics card it is for (no BUILD.json): add --backend cuda, hip, sycl, metal or cpu", 2)
    target = host_platform()
    ok, why = backend_supported(family, target)
    if not ok:
        raise AddBuildError(f"a {family} engine cannot run on this computer ({why})", 5)
    if detected and family not in (detected, "cpu"):
        raise AddBuildError(f"this is a {family} engine, and this computer's graphics card needs a {detected} engine", 5)
    version = _version_of(exe, folder, build)
    archs = archs_of(build, family)
    if not archs and family == "cuda":
        archs = list(ec.cuda_archs_present())            # built here, for this PC's cards (setup --build builds for them)
    elif not archs and family == "hip":
        archs = list(ec.hip_archs_present())
    if not archs and family != "cpu":
        raise AddBuildError("the build does not say which cards it has code for (no archs in BUILD.json), and this PC's cards could not be read", 2)
    name = f"{version}-{target}-{family}{LOCAL_SUFFIX}"
    engines = ec.engine_dir(root)
    final = engines / name
    if final.exists():
        raise AddBuildError(f"a local engine {version} is already added ({final}); remove it first with `strata components remove {name}`", 2)
    engines.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".add-", dir=engines))
    try:
        entries = []
        for src in _packed(folder, exe, shape, root, family):
            dst = staging / src.name
            shutil.copy2(src, dst)
            entries.append({"path": src.name, "sha256": _sha256(dst), "bytes": dst.stat().st_size})
        manifest = {"schema_version": 2, "id": component, "name": component, "version": version, "platform": target,
                    "backend": family, "archs": archs, "min_driver": {}, "build_id": "local:" + str(build.get("source") or "unknown"),
                    "min_runtime": None, "entrypoint": exe.name, "files": entries, "signature": None, "local": True,
                    "notes": "built on this computer (strata components add-build); not signed by Strata"}
        if shape:
            manifest["shape"] = shape
        (staging / ec.MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        read = ec.read_manifest(staging, component)
        ec.verify(read, full=True)
        os.replace(staging, final)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return {"folder": name, "version": version, "backend": family, "archs": manifest["archs"], "files": len(entries),
            "bytes": sum(e["bytes"] for e in entries), "path": str(final), "component": component, "shape": shape}
