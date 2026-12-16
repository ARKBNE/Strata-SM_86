"""The `.photon` v1 container: its header, read over HTTP, and the family its `runtime.source` names.

Pure data and small helpers, in the manner of `inkling_family.py` / `qwen4_family.py`: the layout mirrors
`engine/include/strata/photon/photon_file.hpp` (magic, u64 header length, JSON header, 4 KiB alignment, member
offsets payload-relative) and the container is read the way `strata` reads it, so the two cannot drift on the keys.
The members themselves are downloaded by setup's own `download()` / `parallel_download()` (`terminal/setup.py`),
which is why nothing here writes a file.

A `.photon` holds the model's own `base.gguf` unaltered and the HierGen sidecar (`hierarchy.gguf`).  Owner's
decision (2026-12-14, `docs/photon-investigation.md` §3.5.4): setup extracts the members and hands `base.gguf` to
the engine as `--native`, so this module's job is to name the members, their SHA-256 and the family - not to open
the container inside the engine.
"""

from __future__ import annotations

import json
import struct
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from . import acquisition, netpolicy

#: The container's first eight bytes (`photon_file.hpp` kMagic).
MAGIC = b"PHOTON1\n"
#: Every member starts on this boundary; the header is padded to it (`photon_file.hpp` kAlignment).
ALIGNMENT = 4096
#: The JSON header may not be longer than this (`photon_file.hpp` kHeaderLimit).
HEADER_LIMIT = 128 * 1024
#: The two members a published container carries, in the order the header lists them.
BASE_MEMBER = "base.gguf"
HIERARCHY_MEMBER = "hierarchy.gguf"

#: How many bytes one read of a member takes (4 MiB: a 16.4 GiB member is copied in blocks, not one byte at a time).
CHUNK = 1 << 22

#: `runtime.source.architecture` -> the Strata family that runs it.  The keys are the arches `strata` classifies
#: (`engine/include/strata/artifact/model_family.hpp`, `model_family_from_arch`) and the ones the host names
#: (`strata_control/inkling_family.py` ARCH, `strata_control/qwen4_family.py`).
ARCH_TO_FAMILY = {
    "inkling2": "inkling-2-mini",
    "inkling2_loop": "inkling-2-mini",
    "inkling2_loop_text": "inkling-2-mini",
    "qwen4exp": "qwen4-35b-a3b",
}


def open_url(req, *, timeout=None):
    """The module's one network call, so `setup.py`'s `_urlopen` and the tests replace it in one place: netpolicy's
    opener, the bounded name lookup and the stalled-read rule of every other request on this path."""
    return netpolicy.urlopen(req, timeout=timeout)


def family_of(arch) -> str | None:
    """The family a container's `runtime.source.architecture` names ("inkling-2-mini", "qwen4-35b-a3b"), or None
    when the architecture is one Strata does not run (the reason goes to the caller, which fails with one sentence)."""
    return ARCH_TO_FAMILY.get(str(arch or "").strip())


def photon_align(n: int) -> int:
    """The first 4 KiB boundary at or after `n` (`photon_file.hpp` photon_align: photon_align(0) is 0, the header
    itself is not padded to a boundary, its members are)."""
    return (int(n) + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


@dataclass
class Member:
    """One member of the container, as its header entry describes it."""

    name: str
    offset: int                 # payload-relative, like photon_file.hpp's Member::offset
    size: int
    sha256: str                 # as the container declares it

    def to_dict(self) -> dict:
        return {"name": self.name, "offset": self.offset, "size": self.size, "sha256": self.sha256}


@dataclass
class PhotonHeader:
    """A `.photon` v1 header: the member table and the `runtime` block it was written with.

    `runtime.source` is the model the sidecar belongs to (`architecture`, `path`, `bytes`, `width`, ...) and
    `runtime.hierarchy` the training settings and the two hashes (`source_sha256`, `weights_sha256`)."""

    path: str = ""
    version: int = 1
    members: tuple = ()
    runtime: dict = field(default_factory=dict)
    header_json: str = ""

    #: The JSON text of the header exactly as the file holds it (kept so that `header_bytes` is the file's own
    #: padding, not a re-serialisation of it).
    header_raw: bytes = b""

    @property
    def header_bytes(self) -> int:
        """How many bytes the file holds before the first member: the magic, the length, the JSON, padded to the
        4 KiB boundary (`photon_file.hpp` - the members' offsets are payload-relative)."""
        return photon_align(len(MAGIC) + 8 + len(self.header_raw))

    @property
    def source(self) -> dict:
        return dict(self.runtime.get("source") or {})

    @property
    def hierarchy(self) -> dict:
        return dict(self.runtime.get("hierarchy") or {})

    @property
    def architecture(self) -> str:
        return str(self.source.get("architecture") or "")

    @property
    def family(self) -> str | None:
        return family_of(self.architecture)

    def member(self, name: str) -> Member | None:
        for m in self.members:
            if m.name == name:
                return m
        return None

    @property
    def base(self) -> Member | None:
        """The model's own GGUF (`runtime.source.path`, else the member named `base.gguf`), or None when the
        container has neither - a header with no `runtime.source` is still readable, its members are just unlabelled."""
        want = str(self.source.get("path") or "").strip() or BASE_MEMBER
        return self.member(want) or self.member(BASE_MEMBER)

    @property
    def sidecar(self) -> Member | None:
        """The HierGen weights (`runtime.hierarchy.weights`, else the member named `hierarchy.gguf`)."""
        want = str(self.hierarchy.get("weights") or "").strip() or HIERARCHY_MEMBER
        return self.member(want) or self.member(HIERARCHY_MEMBER)

    @property
    def bytes_total(self) -> int:
        """The bytes the member table holds, with the padding between the members left out.

        This is NOT the length of a `.photon` on the disk, and not what a download of one should be asked for: the
        members do not have to sit back to back, and the last one may be followed by anything."""
        return sum(m.size for m in self.members)

    @property
    def bytes_end(self) -> int:
        """The offset just past the last byte the container declares: `header_bytes` plus the largest
        `offset + size` of its member table (`photon_file.cpp` 293-296, `payload_end_`).

        `bytes_total` is the members' own bytes; this is the length the container says it is, the padding between
        the members included.  A tail past the last declared byte is possible and not a fault - the engine reads a
        member by its own offset and size (`photon_file.hpp` 95-107) and never looks further - which is why
        `photon_fetch()` treats this as the least a download must reach, not as the length the server should have."""
        end = self.header_bytes
        for m in self.members:
            end = max(end, self.header_bytes + m.offset + m.size)
        return end

    def to_dict(self) -> dict:
        return {"path": self.path, "version": self.version, "architecture": self.architecture,
                "family": self.family, "members": [m.to_dict() for m in self.members],
                "source": self.source, "hierarchy": self.hierarchy}


class PhotonHeaderError(Exception):
    """A file that is not a PHOTON v1 container, or a header that cannot be read."""


def parse_header(raw: bytes, *, path: str = "") -> PhotonHeader:
    """A header from bytes that start at the container's first byte (`photon_file.hpp`, `PhotonFile::open`).

    Raises `PhotonHeaderError` with one plain sentence when the magic, the length, the JSON or an entry is wrong;
    nothing is guessed here - a container whose keys Strata does not know is refused by the caller, not filled in."""
    if len(raw) < len(MAGIC) + 8:
        raise PhotonHeaderError(f"too short to be a PHOTON v1 container ({len(raw)} bytes): {path or 'the file'}")
    if raw[: len(MAGIC)] != MAGIC:
        raise PhotonHeaderError(f"not a PHOTON v1 container (the first 8 bytes are not {MAGIC!r}): {path or 'the file'}")
    (n,) = struct.unpack_from("<Q", raw, len(MAGIC))
    if n == 0 or n > HEADER_LIMIT:
        raise PhotonHeaderError(f"the container header length {n} is outside 1..{HEADER_LIMIT}: {path or 'the file'}")
    if len(raw) < len(MAGIC) + 8 + n:
        raise PhotonHeaderError(f"the container header is truncated ({n} bytes of JSON, {len(raw)} bytes read): "
                                + (path or "the file"))
    raw_json = raw[len(MAGIC) + 8: len(MAGIC) + 8 + n]
    try:
        header = json.loads(raw_json.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise PhotonHeaderError(f"the container header is not JSON ({exc}): {path or 'the file'}") from exc
    if not isinstance(header, dict):
        raise PhotonHeaderError(f"the container header is not a JSON object: {path or 'the file'}")
    return build_header(header, path=path, raw=raw_json)


def build_header(header: dict, *, path: str = "", raw: bytes = b"") -> PhotonHeader:
    """A `PhotonHeader` from a parsed JSON header (the same keys `photon_file.cpp` reads).  `raw` is the header's own
    bytes as the file holds them, so that `header_bytes` is the file's real padding."""
    entries = header.get("entries")
    if not isinstance(entries, list) or not entries:
        raise PhotonHeaderError("the container header holds no member table: " + (path or "the container"))
    members: list = []
    for e in entries:
        if not isinstance(e, dict):
            raise PhotonHeaderError("a member entry of the container header is not an object: " + (path or "the container"))
        name = str(e.get("name") or "").strip()
        if not name:
            raise PhotonHeaderError("a member entry of the container header has no name: " + (path or "the container"))
        try:
            offset = int(e.get("offset", 0))
            size = int(e.get("size", 0))
        except (TypeError, ValueError) as exc:
            raise PhotonHeaderError(f"the member {name} has a size or offset that is not a number ({exc}): "
                                    + (path or "the container")) from exc
        members.append(Member(name=name, offset=offset, size=size, sha256=str(e.get("sha256") or "").strip().lower()))
    runtime = header.get("runtime")
    if not isinstance(runtime, dict):
        raise PhotonHeaderError("the container header has no runtime block: " + (path or "the container"))
    out = PhotonHeader(path=path, version=int(header.get("version") or 1), members=tuple(members),
                       runtime=runtime, header_json=json.dumps(header, ensure_ascii=False, sort_keys=True),
                       header_raw=raw)
    # A container whose runtime names a member that is not in the table is refused here, not later: the engine and
    # this module would disagree about which file is the model.  A container with no runtime block at all (a test
    # bundle) keeps its member table and is refused by the caller, which needs a family to install.
    named = {k: str((runtime.get(k) or {}).get("path") or (runtime.get(k) or {}).get("weights") or "")
             for k in ("source", "hierarchy")}
    present = {m.name for m in members}
    for role, want in (("source", named["source"]), ("hierarchy", named["hierarchy"])):
        # a runtime that names a member the table does not hold is a broken container: say it here, once, rather
        # than let the engine and this module disagree about which file is the model
        if want and want not in present:
            raise PhotonHeaderError(f"runtime.{role} names {want}, which the member table does not hold: " + (path or "the container"))
    return out


def read_header(url: str, *, timeout: float = 30.0) -> PhotonHeader:
    """The header of a `.photon` over HTTP(S) (a Hugging Face resolve URL or a local path): two ranged GETs, no
    download of the model.  The header is the first bytes of the file, so this costs one round trip."""
    p = str(url)
    if not p.startswith(("http://", "https://")):
        return read_header_file(Path(p))
    req = urllib.request.Request(p, headers={"User-Agent": "strata-setup", "Range": f"bytes=0-{HEADER_LIMIT - 1}"})
    # acquisition.require(): a start or a serve never reads a container, and STRATA_NO_ACQUIRE=1 refuses one here as
    # everywhere else.  The request itself goes through netpolicy's opener (a bounded name lookup, the stalled-read
    # rule) by way of the module's own request helper, which is what the network rule's check looks at.
    acquisition.require("a PHOTON container's header")
    with open_url(req, timeout=timeout) as r:
        raw = r.read(HEADER_LIMIT + 8 + len(MAGIC))
    try:
        return parse_header(raw, path=p)
    except PhotonHeaderError as exc:
        raise PhotonHeaderError(str(exc)) from exc


def read_header_file(path: Path) -> PhotonHeader:
    """The header of a `.photon` on disk (a file the person already has)."""
    with Path(path).open("rb") as fh:
        raw = fh.read(HEADER_LIMIT + 8 + len(MAGIC))
    return parse_header(raw, path=str(path))


def extract_member(container: Path, header: PhotonHeader, name: str, dst: Path) -> int:
    """One member of a container that is already on the disk, copied out at the entry's own offset.

    `container` is the whole `.photon`; the member starts at `header.header_bytes + entry offset`
    (`photon_file.hpp`: the offsets are payload-relative).  The bytes are copied in chunks and the copy is written to
    `dst` under its own name, so a stopped extraction resumes by size.  Returns the number of bytes written."""
    member = header.member(name)
    if member is None:
        raise PhotonHeaderError(f"the container has no member {name}: {container}")
    start = header.header_bytes + member.offset
    have = Path(container).stat().st_size
    if have < start + member.size:
        raise PhotonHeaderError(f"{name} is not whole in the container: it starts at {start:,} and holds "
                                f"{member.size:,} bytes, the file is {have:,} ({container})")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    with Path(container).open("rb") as src, dst.open("wb") as out:
        src.seek(start)
        left = member.size
        while left:
            block = src.read(min(CHUNK, left))
            if not block:
                break
            out.write(block)
            done += len(block)
            left -= len(block)
    if done != member.size:
        raise PhotonHeaderError(f"{name} is {done:,} bytes in the container, the entry says {member.size:,}: {container}")
    return done


def member_plan(header: PhotonHeader, folder: Path) -> list:
    """Where each member is kept and what is still missing: [{"member", "path", "size", "have", "todo", "sha256"},
    ...] with `have` the bytes already on the disk (a whole file, or a `.part`), `todo` what is left.  A member that
    is already whole and carries the pinned SHA-256 has `todo == 0`."""
    out: list = []
    for m in header.members:
        p = Path(folder) / m.name
        have = 0
        if p.is_file():
            have = p.stat().st_size
        elif (p.with_name(p.name + ".part")).is_file():
            have = (p.with_name(p.name + ".part")).stat().st_size
        have = min(have, m.size)
        out.append({"member": m, "path": p, "size": m.size, "have": have, "todo": m.size - have,
                    "sha256": m.sha256, "whole": have == m.size and not m.sha256})
    return out


def download_bytes(header: PhotonHeader) -> int:
    """How many bytes a fresh download of the container's members is (what the disk-space line shows)."""
    return header.bytes_total