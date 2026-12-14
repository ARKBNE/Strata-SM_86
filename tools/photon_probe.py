"""tools/photon_probe.py - read the headers of a `.photon` v1 container WITHOUT downloading the whole file.

A `.photon` is `b"PHOTON1\n"` + <u64 header length> + a UTF-8 JSON header (<= 128 KiB) + padding to a 4 KiB
boundary + two payloads (`base.gguf`, `hierarchy.gguf`), each 4 KiB aligned.  A GGUF's own header is magic
`GGUF`, a version (1, 2 or 3), the KV and tensor counts, then the KV metadata and the tensor infos.  This tool
reads only those leading bytes with HTTP range requests, so a 20 GiB container's sidecar (names, shapes,
types and the `photon.*` settings) can be checked over the network without the download.

The header layout is the one measured from the published sidecars, not guessed (owner, 2026-12-14):

    magic "GGUF" | u32 version | u64 n_tensors | u64 n_kv
    metadata, n_kv entries:   u64 name length | name | u32 value type | value
        4 = uint32:  four bytes                8 = string: u64 byte count | bytes
        1 = array:   u32 element type | u64 element count, and NO payload (the values are tensor data)
    tensor infos, n_tensors entries:  u64 name length | name | u32 n_dims | u64 dims[n] | u32 ggml type | u64 offset
    padding to the alignment, then the tensor data.

`NDTNHT4/Qwen4-35B-A3B-FP8-Abliterated-IQ4_XS-PHOTON`'s sidecar is written by gguf-py, which uses the same
widths; the Inkling sidecar is the one whose two array metadata entries carry no payload.  A file that does
not read this way is reported, not walked for other widths.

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
#: more KV pairs (or tensors) than this in a header means the counts were read at the wrong offset
MAX_KV = 4096
MAX_TENSORS = 65536
#: the tensor data of a sidecar sits on a 32-byte boundary (gguf-py's own alignment)
DATA_ALIGNMENT = 32

# The ggml tensor types by id, as gguf-py names them (only the ids a sidecar carries here)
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


def aligned(x: int, on: int = ALIGNMENT) -> int:
    return (x + on - 1) // on * on


class Header:
    """The bytes of one member's header, read in windows and handed out one at a time.

    `limit` bounds the whole walk: a metadata value whose length runs past it holds a number that was read
    wrong (an off-by-one in the layout, a type that is not the one assumed), and reading it out would be
    gigabytes, not a header.
    """

    def __init__(self, g: RangeGet, at: int, limit: int):
        self.g = g
        self.at = at                       # the absolute offset of the first byte after the counts
        self.limit = limit
        self.p = 0

    def take(self, n: int) -> bytes:
        # one request per take, and never more than the walk is allowed to read
        if n <= 0:
            raise ValueError("the GGUF header asks for no bytes")
        if self.p + n > self.limit:
            raise ValueError(f"the GGUF header needs more than {self.limit} bytes (at {self.p} + {n})")
        out = self.g.get(self.at + self.p, n)
        if len(out) != n:
            raise ValueError(f"the GGUF header ends after {self.p + len(out)} bytes (wanted {n} at {self.at + self.p})")
        self.p += n
        return out

    def take_u64(self) -> int:
        return read_u64(self.take(8))

    def take_u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def take_str(self) -> str:
        """A name or a string value: a u64 length, then that many bytes."""
        n = self.take_u64()
        if n > self.limit - self.p:
            raise ValueError(f"a string of {n} bytes does not fit in the {self.limit - self.p} bytes left")
        return self.take(n).decode("utf-8", "replace")


class Reader:
    """The GGUF header of a file: magic, version, counts, KV metadata and tensor infos.

    The layout is fixed (see the module docstring); a value whose type or length is nonsense stops the walk
    (`truncated` says why) instead of reading gigabytes on the strength of one mis-read number.
    """

    def __init__(self, g: RangeGet, limit: int = 4 << 20, verbose: bool = False):
        self.g = g
        head = g.get(0, 4096)
        if verbose:
            sys.stderr.write(f"[probe] source={g.source} base={g.base} size={g.size}\n")
            sys.stderr.write(f"[probe] head[0:32]={head[:32].hex(' ')}\n")
        if head[:4] != b"GGUF":
            raise ValueError("not a GGUF (bad magic)")
        self.version = struct.unpack_from("<I", head, 4)[0]     # 1, 2 or 3
        if self.version not in (1, 2, 3):
            raise ValueError(f"unsupported GGUF version {self.version}")
        # The counts are u64 in every version and both are small: the tensor count first, then the metadata
        # count.  A file that puts a big number where the tensor count should be has a layout this reader does
        # not know, and says so instead of guessing.
        n_tensors = read_u64(head[8:16])
        n_kv = read_u64(head[16:24])
        if n_tensors > MAX_TENSORS or n_kv > MAX_KV:
            raise ValueError(f"implausible GGUF counts (n_tensors={n_tensors}, n_kv={n_kv})")
        off = 24 if self.version == 3 else 32   # v3 has no `general.alignment` field, v1/v2 carry one
        self.limit = limit
        self.n_kv, self.n_tensors = n_kv, n_tensors
        self.meta: dict = {}
        self.tensors: list = []
        self.truncated: str | None = None
        if verbose:
            sys.stderr.write(f"[probe] version={self.version} off={off} n_kv={n_kv} n_tensors={n_tensors}\n")
        h = Header(g, off, limit)
        try:
            for _ in range(n_kv):
                name = h.take_str()
                vt = h.take_u32()
                self.meta[name] = self._value(h, name, vt)
                if verbose:
                    sys.stderr.write(f"[probe] kv {name!r} type={vt} p={h.p}\n")
            for _ in range(n_tensors):
                name = h.take_str()
                n_dims = h.take_u32()
                if n_dims > 8:
                    raise ValueError(f"{name} has {n_dims} dimensions")
                shape = list(struct.unpack("<" + "Q" * n_dims, h.take(8 * n_dims))) if n_dims else []
                ttype = type_name(h.take_u32())
                doff = h.take_u64()
                self.tensors.append({"name": name, "shape": shape, "type": ttype, "offset": doff})
        except (ValueError, struct.error) as e:
            self.truncated = str(e)
            if verbose:
                sys.stderr.write(f"[probe] stopped: {self.truncated}\n")
        # the tensor data starts on the next alignment boundary after the tensor-info block
        self.meta_end = off if self.truncated else None
        self.infos_end = h.p
        self.data_start = aligned(off + h.p, DATA_ALIGNMENT)

    @staticmethod
    def _value(h: Header, name: str, vt: int):
        """One metadata value.  4 = uint32 (four bytes), 8 = string (u64 length + bytes),
        1 = array (a u32 element type and a u64 element count, and no payload: the values are tensor data)."""
        if vt == 4:
            return h.take_u32()
        if vt == 8:
            return h.take_str()
        if vt == 1:
            ele = h.take_u32()
            count = h.take_u64()
            return {"element_type": type_name(ele), "count": count}
        raise ValueError(f"{name} has value type {vt}")

    def find(self, name: str):
        for t in self.tensors:
            if t["name"] == name:
                return t
        return None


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
            pay = photon_payload(g, entry, start + entry["offset"])
            r = Reader(pay)
            print(f"\n{name}: gguf v{r.version} kv={r.n_kv} tensors={r.n_tensors} data_start={r.data_start}"
                  + (f"  TRUNCATED: {r.truncated}" if r.truncated else ""))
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
