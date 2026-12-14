"""tools/photon_probe.py - read the headers of a `.photon` v1 container WITHOUT downloading the whole file.

A `.photon` is `b"PHOTON1\n"` + <u64 header length> + a UTF-8 JSON header (<= 128 KiB) + padding to a 4 KiB
boundary + two payloads (`base.gguf`, `hierarchy.gguf`), each 4 KiB aligned.  A GGUF's own header is magic
`GGUF`, a version (1, 2 or 3), the KV and tensor counts, then the KV metadata and the tensor infos.  This tool
reads only those leading bytes with HTTP range requests, so a 20 GiB container's sidecar (names, shapes,
types and the `photon.*` settings) can be checked over the network without the download.

    python -X utf8 tools/photon_probe.py https://huggingface.co/<owner>/<repo>/resolve/main/<file>.photon
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import urllib.request
from pathlib import Path

MAGIC = b"PHOTON1\n"
ALIGNMENT = 4096
HEADER_LIMIT = 128 * 1024

# The ggml tensor types by id, as gguf-py names them (only the ids a header can carry here)
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ2_S", 20: "IQ3_XXS",
         21: "IQ3_XS", 22: "IQ3_S", 23: "IQ3_XXS2", 24: "IQ4_XS", 25: "IQ4_NL", 26: "IQ1_S", 27: "IQ1_M",
         30: "BF16", 34: "Q4_1", 36: "BF16_2", 37: "Q5_1_2", 38: "TQ1_0", 39: "TQ2_0"}


def type_name(t: int) -> str:
    return TYPES.get(t, f"ggml_type_{t}")


class RangeGet:
    """Byte ranges of one URL (HTTP) or one local file.  `base` is the absolute byte offset of this reader
    inside the file it was handed (a container member); `size` is this reader's own byte count."""

    def __init__(self, source: str, size: int | None = None, base: int = 0):
        self.source = source
        self.base = base
        self.remote = source.startswith(("http://", "https://"))
        # a Hugging Face file URL redirects (302) to the CDN; the first range follows it and keeps the
        # signed URL it landed on, so every later range - and every container member - reads the same object
        self.url = source
        self.resolved = None
        self.size = size if size is not None else (Path(source).stat().st_size if not self.remote else None)

    def get(self, offset: int, length: int) -> bytes:
        """[base + offset, base + offset + length) of the file, clamped to this reader's own byte count when known."""
        length = min(length, self.size - offset) if self.size is not None else length
        if length <= 0:
            return b""
        if not self.remote:
            with open(self.source, "rb") as f:
                f.seek(self.base + offset)
                return f.read(length)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.base + offset}-{self.base + offset + length - 1}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read()
            if self.resolved is None:
                self.resolved = r.geturl()
                self.url = self.resolved
            total = (r.headers.get("Content-Range") or "").rsplit("/", 1)[-1]
            if total.isdigit() and self.size is None:
                self.size = int(total)
            return body


def read_u64(b: bytes) -> int:
    return struct.unpack_from("<Q", b, 0)[0]


def aligned(x: int) -> int:
    return (x + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


class Header:
    """A GGUF header read through a growing window: `take` hands out bytes and moves the cursor."""

    def __init__(self, g: RangeGet, at: int):
        self.g = g
        self.at = at                       # the absolute offset of the first byte after the counts
        self.window = bytearray(g.get(at, 64 << 10))
        self.p = 0

    def take(self, n: int) -> bytes:
        # grow by the room asked for, never by less: a short read must not loop for ever
        guard = 0
        while self.p + n > len(self.window):
            self.window.extend(self.g.get(self.at + len(self.window), max(64 << 10, n)))
            guard += 1
            if guard > 64:
                raise ValueError("the GGUF header runs past 4 MiB")
        out = bytes(self.window[self.p:self.p + n])
        self.p += n
        return out

    def take_u64(self) -> int:
        return read_u64(self.take(8))


class Reader:
    """The GGUF header of a file: magic, version, counts, KV metadata and tensor infos."""

    def __init__(self, g: RangeGet):
        self.g = g
        head = g.get(0, 4096)
        if head[:4] != b"GGUF":
            raise ValueError("not a GGUF (bad magic)")
        self.version = struct.unpack_from("<I", head, 4)[0]     # 1, 2 or 3; 3 carries no alignment field
        if self.version not in (1, 2, 3):
            raise ValueError(f"unsupported GGUF version {self.version}")
        off = 8 if self.version == 3 else 24
        if self.version >= 2:
            n_kv = read_u64(head[off:off + 8])
            n_tensors = read_u64(head[off + 8:off + 16])
            off += 16
        else:
            n_kv = struct.unpack_from("<I", head, off)[0]
            n_tensors = struct.unpack_from("<I", head, off + 4)[0]
            off += 8
        self.n_kv, self.n_tensors = n_kv, n_tensors
        h = Header(g, off)
        self.meta: dict = {}
        for _ in range(n_kv):
            name = h.take(h.take_u64()).decode("utf-8", "replace")
            vt = h.take(1)[0]
            self.meta[name] = read_value(h, vt)
        self.tensors: list = []
        for _ in range(n_tensors):
            name = h.take(h.take_u64()).decode("utf-8", "replace")
            n_dims = h.take(1)[0]
            shape = list(struct.unpack("<" + "Q" * n_dims, h.take(8 * n_dims)))
            if self.version >= 3:                       # v3: the type is a string
                ttype = h.take(h.take_u64()).decode("utf-8", "replace")
            else:
                ttype = type_name(struct.unpack("<I", h.take(4))[0])
            offset = h.take_u64()
            self.tensors.append({"name": name, "shape": shape, "type": ttype, "offset": offset})
        # the tensor data starts at the next 4 KiB boundary after the tensor-info block
        self.data_start = aligned(off + h.p)

    def find(self, name: str):
        for t in self.tensors:
            if t["name"] == name:
                return t
        return None


def read_value(h: Header, vt: int):
    """One GGUF value; an array's element type is the next byte, its length the u64 after it."""
    name = {0: "uint8", 1: "int8", 2: "uint16", 3: "int16", 4: "uint32", 5: "int32", 6: "float32", 7: "bool",
            8: "string", 9: "array", 10: "uint64", 11: "int64", 12: "float64"}.get(vt, f"type{vt}")
    if name == "string":
        return h.take(h.take_u64()).decode("utf-8", "replace")
    if name == "array":
        ele = h.take(1)[0]
        n = h.take_u64()
        return [read_value(h, ele) for _ in range(n)]
    if name == "bool":
        return bool(h.take(1)[0])
    if name == "float32":
        return struct.unpack("<f", h.take(4))[0]
    if name == "float64":
        return struct.unpack("<d", h.take(8))[0]
    if name in ("int8", "uint8"):
        return h.take(1)[0]
    if name in ("int16", "uint16"):
        return struct.unpack("<" + ("h" if name == "int16" else "H"), h.take(2))[0]
    if name in ("int32", "uint32"):
        return struct.unpack("<" + ("i" if name == "int32" else "I"), h.take(4))[0]
    if name in ("int64", "uint64"):
        return h.take_u64()
    raise ValueError(f"unknown GGUF value type {vt}")


def photon_header(g: RangeGet) -> tuple[dict, int]:
    """The container header and where the payloads start (aligned to 4 KiB past the header's own bytes)."""
    head = g.get(0, 16 + HEADER_LIMIT)
    if head[:8] != MAGIC:
        raise ValueError("not a PHOTON v1 container (bad magic)")
    n = read_u64(head[8:16])
    if not 1 <= n <= HEADER_LIMIT:
        raise ValueError(f"bad PHOTON header length {n}")
    raw = head[16:16 + n]
    return json.loads(raw.decode("utf-8")), aligned(16 + n)


def photon_payload(g: RangeGet, entry: dict, offset: int) -> RangeGet:
    """One payload's own reader: the same file and the same resolved URL, addressed from the payload's own start."""
    out = RangeGet(g.source, entry["size"])
    out.url = g.url
    out.resolved = g.resolved
    out.base = offset
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", help="a .photon file: an http(s) URL or a local path")
    ap.add_argument("member", nargs="?", default=None, help="the member name inside the container (default: the last entry)")
    ap.add_argument("--all", action="store_true", help="read every member's header, not only the last one")
    ap.add_argument("--skip", default="", help="comma-separated member names to skip (the base GGUF is heavy)")
    args = ap.parse_args()
    g = RangeGet(args.source)
    log = lambda s: sys.stderr.write(s)      # progress goes to stderr, the report to stdout
    header, start = photon_header(g)
    print(f"format={header.get('format')} version={header.get('version')} entries={[e['name'] for e in header['entries']]}")
    for e in header["entries"]:
        print(f"  {e['name']}: offset={e['offset']} size={e['size']} sha256={e['sha256']}")
    rt = header.get("runtime", {})
    print("runtime.format =", rt.get("format"))
    print("runtime.source =", json.dumps(rt.get("source", {}), ensure_ascii=False))
    print("runtime.hierarchy =", json.dumps(rt.get("hierarchy", {}), ensure_ascii=False))
    print("runtime.compatibility =", json.dumps(rt.get("compatibility", {}), ensure_ascii=False))
    if "calibration" in rt:
        print("runtime.calibration keys =", list(rt["calibration"])[:20])
    names = [e["name"] for e in header["entries"]]
    members = names if args.all else [args.member or names[-1]]
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    for name in members:
        if name in skip:
            log(f"[skip] {name}\n")
            continue
        entry = next(e for e, n in zip(header["entries"], names) if n == name)
        log(f"[read] {name} {entry['size']} bytes\n")
        try:
            r = Reader(photon_payload(g, entry, start + entry["offset"]))
            print(f"\n{name}: gguf v{r.version} kv={r.n_kv} tensors={r.n_tensors} data_start={r.data_start}")
            for k, v in r.meta.items():
                print(f"  meta {k} = {json.dumps(v, ensure_ascii=False)}")
            shown = r.tensors if len(r.tensors) <= 20 else r.tensors[:20]
            for t in shown:
                print(f"  tensor {t['name']} shape={t['shape']} type={t['type']} offset={t['offset']}")
            if len(r.tensors) > 20:
                print(f"  ... {len(r.tensors) - 20} more tensors")
        except Exception as e:                                  # noqa: BLE001 - a report, not a crash
            print(f"\n{name}: header not readable ({e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())