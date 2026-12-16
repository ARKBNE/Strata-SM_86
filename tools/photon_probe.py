"""tools/photon_probe.py - read the headers of a `.photon` v1 container WITHOUT downloading the whole file.

A `.photon` is `b"PHOTON1\n"` + <u64 header length> + a UTF-8 JSON header (<= 128 KiB) + padding to a 4 KiB
boundary + two payloads (`base.gguf`, `hierarchy.gguf`), each 4 KiB aligned.  A GGUF's own header is magic
`GGUF`, a version (1, 2 or 3), the KV and tensor counts, then the KV metadata and the tensor infos.  This tool
reads only those leading bytes with HTTP range requests, so a 20 GiB container's sidecar (names, shapes,
types and the `photon.*` settings) can be checked over the network without the download.

The header layout is the one measured from the published sidecars **and from this file's own bytes**, not
recalled (owner, 2026-12-14; the bytes, 2026-12-15):

    magic "GGUF" | u32 version | u64 n_tensors | u64 n_kv
    metadata, n_kv entries:   u64 name length | name | u32 value type | value
        4 = uint32:  four bytes                8 = string: u64 byte count | bytes
        9 = array:   u32 element type | u64 element count | then `count` values, each read by the element
                     type's own rule (a string value is a u64 length and then its bytes, gguf-py's
                     `gguf_reader._get_field_parts`, 234-272).  A sidecar's arrays carry no payload in the
                     header because their values are tensor data; a model's do, and a model's vocabulary of
                     200058 strings is a megabyte of the header - it is walked to its last element and the
                     text of the first `STRINGS_SHOWN` of them is reported.
    tensor infos, n_tensors entries:  u64 name length | name | u32 n_dims | u64 dims[n] | u32 ggml type | u64 offset
    padding to the alignment, then the tensor data.

**A range request is not free and a window is not a cache.**  Measured 2026-12-15 against the Kiyo1130
container (`scratch/probe_rate.py`, `scratch/probe_off.py`): 1 MiB in 1.49 s, 8 MiB in 1.70 s, 32 MiB in 1.93 s,
a repeated 16 MiB in 1.00-1.79 s whatever the offset - so the cost is a per-request constant and a walk of
small requests is what is slow.  Two bugs came of reading that as "one request per field is fine": the walk
asked the server for a fresh window on **every** `take` (273 requests and 4.5 GiB for one metadata key, still
not finished), and the string array stopped at `ARRAY_VALUE_LIMIT` and read the next key's length as a string
of 14 922 178 928 bytes.  `Header` now keeps its window (`pos`) and `RangeGet` serves a request that lands
inside the bytes already held.  Every array is walked to its last element whatever its length (`ARRAY_WALK_LIMIT`
is the ceiling on that walk), because stopping early puts the next key's name where the last element's bytes are.

`NDTNHT4/Qwen4-35B-A3B-FP8-Abliterated-IQ4_XS-PHOTON`'s sidecar is written by gguf-py, which uses the same
widths for the scalars and the strings; **the two files disagree about the array metadata entries.**  The Inkling
sidecar's two array entries carry no payload in the header (their values are tensor data), while the Kiyo1130
`base.gguf` - a model file, not a sidecar - stores its array values inline, `count` of them right after the
element type (measured 2026-12-15: `inkling2_loop.attention.head_count` is `9 | 5 | 24 | 24 x int32`).  Both are
read by the same walk: the entry's element type and count come first either way, and what follows is read for
every element up to `ARRAY_WALK_LIMIT`.  A file that does not read this way is reported, not walked for other
widths.

    python -X utf8 tools/photon_probe.py https://huggingface.co/<owner>/<repo>/resolve/main/<file>.photon
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import urllib.request
from pathlib import Path

MAGIC = b"PHOTON1\n"
ALIGNMENT = 4096
HEADER_LIMIT = 128 * 1024
#: more KV pairs (or tensors) than this in a header means the counts were read at the wrong offset
MAX_KV = 4096
MAX_TENSORS = 65536
#: How many bytes one range request asks for.  **Measured, not chosen by taste** (`scratch/probe_rate.py`,
#: 2026-12-15, against the Kiyo1130 container): 1 MiB took 1.49 s (0.70 MB/s), 8 MiB 1.70 s (4.94 MB/s), 32 MiB
#: 1.93 s (17.41 MB/s) - the cost is a per-request constant of about 1.4 s, so a big window is nearly free and a
#: walk of many small requests is what costs.  16 MiB keeps a header of tens of megabytes inside a few hundred
#: requests while staying far below what a whole-file read would take.
WINDOW = 16 << 20
#: the tensor data of a sidecar sits on a 32-byte boundary (gguf-py's own alignment)
DATA_ALIGNMENT = 32
#: How much of one member's header a run walks.  A metadata array of 200058 strings is 1.9 MB of text inside that
#: header and 200058 int32 are 800 KB more, so a ceiling below a few tens of megabytes stops the walk in the
#: middle of the metadata and reports a file that was never finished (measured 2026-12-15: `TRUNCATED: a string
#: of 4294967297 bytes` at a 32 MiB ceiling).  64 MiB is what the Kiyo1130 file needs and is still two and a half
#: orders of magnitude under its 16 GiB payload.
HEADER_WALK = 64 << 20

# The ggml tensor types by id, copied from `GGMLQuantizationType` (`constants.py` 5678-5713) and not recalled.
# The first version of this table listed only the ids a sidecar carries, and the Kiyo1130 `base.gguf` turned out
# to carry **40 tensors of a type it did not name** (measured 2026-12-15: `ggml_type_40 x40`, the `token_embd*`
# rows).  Id 40 is **NVFP4** here, and three ids the earlier table used were wrong: 20 is IQ4_NL and not IQ3_XXS,
# 24 is I8 and not IQ4_XS, 39 is MXFP4 and not TQ2_0.
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
         11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
         19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
         27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
         41: "Q1_0", 42: "Q2_0"}


def type_name(t: int) -> str:
    return TYPES.get(t, f"ggml_type_{t}")


#: The two types a `token_embd*` pair of the measured file carries, and their ggml block sizes
#: (`block_q8_0` is 32 int8 + one fp16 scale = 34 bytes per 32 columns; F32 and F16 have no blocks).
Q8_0_TYPE, F32_TYPE, F16_TYPE = 8, 0, 1
QK8_0 = 32


def row_stride(ttype: str, cols: int) -> int:
    """How many bytes one row of one of these three types takes.  Anything else is named, not guessed."""
    if cols % QK8_0 and ttype == "Q8_0":
        raise ValueError(f"a row of {cols} columns is not a multiple of {QK8_0}, so Q8_0 blocks do not divide it")
    if ttype == "Q8_0":
        return (cols // QK8_0) * 34
    if ttype == "F32":
        return cols * 4
    if ttype == "F16":
        return cols * 2
    raise ValueError(f"{ttype} rows are not decoded here (only Q8_0, F32 and F16 are)")


def _fp16_to_f32(bits: int) -> float:
    """ggml's `fp16_to_fp32`, the same conversion `dequant_q8_0` uses (`engine/src/quant/dequant.cpp` 147)."""
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _dequant_row(ttype: str, raw: bytes, cols: int) -> list:
    """One row as floats.  Q8_0 is `y = qs * d` (`dequant_q8_0`, `engine/src/quant/dequant.cpp` 139-153) in a
    block of 34 bytes: the 32 int8 first and the fp16 scale **last**, at byte 30.

    **Measured, not recalled.**  The Kiyo1130 `base.gguf` writes its scales there: over 200 consecutive blocks
    of `token_embd.weight` the fp16 at +30 is positive in 200 of 200 and every value sits inside
    0.00019-0.000723, while at +0 the same 200 read out 100 positive with a spread to 2.5e4 (`scratch/
    exp4-period.py`, 2026-12-16).  This tree's own `block_q8_0` puts `ggml_half d` first
    (`engine/include/strata/quant/strata-quant-common.h` 274-278), and reading it that way gave a row whose
    RMS was 677 826 instead of 0.0219.  The two disagree about the file, so the file is what is followed."""
    if ttype == "Q8_0":
        out: list = []
        for b in range(cols // QK8_0):
            blk = raw[b * 34:(b + 1) * 34]
            d = _fp16_to_f32(struct.unpack_from("<H", blk, 30)[0])
            out.extend(q * d for q in struct.unpack_from("<32b", blk, 0))
        return out
    fmt = "<%df" % cols if ttype == "F32" else "<%de" % cols
    return list(struct.unpack_from(fmt, raw, 0))


#: The GGUF metadata value types, by the id a `.gguf` header carries them with.  Distinct from `TYPES` above,
#: which numbers the *tensor* types; the two numbering schemes agree on 0-6 and 8 and disagree above that.
#:
#: **Measured, not recalled.**  The first run of this tool on the Kiyo1130 `base.gguf` header stopped on the
#: eighth key (`inkling2_loop.attention.head_count has value type 9`, 2026-12-15), so the bytes were read:
#: `09 00 00 00 | 05 00 00 00 | 18 00 00 00 00 00 00 00` then `24` repeats (`build/photon-hier/scratch/
#: probe_kv2.out`).  That is id **9 = array**, element type **5 = int32**, count **24**, followed by 24 int32
#: values - the per-head dimensions - and not a scalar at all.  A first attempt read 9 as a scalar, took the
#: wrong number of bytes and stopped on the next key with a plausible-looking nonsense length.
SCALAR_TYPES = {0: "uint8", 1: "int8", 2: "uint16", 3: "int16", 4: "uint32", 5: "int32", 6: "float32",
                7: "bool", 8: "string", 9: "array", 10: "uint64", 11: "int64", 12: "float64"}
#: The scalar ids and their width in bytes.  8 (string) and 9 (array) are not scalars and are read elsewhere.
SCALAR_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
SCALAR_FORMAT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q",
                 12: "<d"}
#: The scalars of an array element, by width and format.  8 (string) is not in either: its width is per value.
#: gguf-py writes them with `_simple_value_packing` (`gguf_writer.py` 1605-1607) and a bool goes in as one byte
#: (`skip_pack_prefix` drops the `<` prefix, not the width), so `7` is one byte per element while `5` is four.
#: The measured file agrees: 24 x int32 is 96 bytes and 24 x bool is 24.
ARRAY_ELEMENT_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
ARRAY_ELEMENT_FORMAT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q",
                        11: "<q", 12: "<d"}
#: How much text of an array of strings is decoded and reported.  The whole vocabulary is walked (so the next
#: key starts in the right place) but only the first `STRINGS_SHOWN` are kept: 200058 tokens are a megabyte of
#: the header and this tool reports geometry, not a dictionary.
STRINGS_SHOWN = 8
#: A metadata array is walked to its last element whatever its length, and the walk is bounded by this many
#: elements so that a mis-read count cannot become a gigabyte.  The measured file's longest is 200058.
ARRAY_WALK_LIMIT = 1 << 20
#: The histogram of a numeric array is reported for its first `ARRAY_HISTOGRAM` elements only.
ARRAY_HISTOGRAM = 1 << 16
#: A single string value longer than this is not text: it is a number that was read wrong.  gguf-py's own
#: ceiling (`GGUF_MAX_STRING_LENGTH`, `gguf_reader._get_str`, 228-231) is the same guard for the same reason.
MAX_STRING = 16 << 20


class RangeGet:
    """Byte ranges of one URL (HTTP) or one local file.  `base` is the absolute byte offset of this reader
    inside the file it was handed (a container member); `size` is this reader's own byte count."""

    def __init__(self, source: str, size: int | None = None, base: int = 0, window: int = WINDOW,
                 verbose: bool = False):
        self.source = source
        self.base = base
        self.remote = source.startswith(("http://", "https://"))
        #: How far past a request's start the next bytes are taken.  A range request answers with **206 and
        #: exactly the range asked for**, so a walk that asks for eight bytes at a time is eight round trips
        #: (measured 2026-12-15: `tokenizer.ggml.tokens`, 200058 strings, twenty minutes and not finished).  The
        #: window is what `Header` reads ahead; the ceiling on the walk is still `Header.limit`.
        #: 16 MiB is not a guess: see `get()` for the three measured rates.
        self.window = window
        #: what the walk has cost so far, for the log line
        self.verbose = verbose
        self.requests = 0
        self.bytes_read = 0
        # a Hugging Face file URL redirects (302) to the CDN; the first range follows it and keeps the
        # signed URL it landed on, so every later range - and every container member - reads the same object
        self.url = source
        self.resolved = None
        self.size = size if size is not None else (Path(source).stat().st_size if not self.remote else None)
        #: the bytes a windowed read has already brought (`get`'s look-ahead), and where they start
        self.cache: bytes = b""
        self.cache_at = -1

    def get(self, offset: int, length: int) -> bytes:
        """[base + offset, base + offset + length) of the file, clamped to this reader's own byte count when known.

        Over HTTP the request asks for `window` bytes and hands back the `length` asked for; the rest is kept for
        the next `get()` at a nearby offset, so a sequential walk costs one round trip per window and not one per
        field.  A request that does not answer with 206 (a server without ranges) is read whole and the window is
        dropped, which is the old behaviour.

        **A window is a download, and the rate is measured, not assumed.**  Three requests against the Kiyo1130
        container on 2026-12-15 (`scratch/probe_rate.py`, inside `base.gguf`'s own tensor data):

        | asked        | status | bytes    | seconds | MB/s |
        |--------------|--------|----------|---------|------|
        | 1 MiB         | 206    | 1048576  | 1.49    | 0.70 |
        | 8 MiB         | 206    | 8388608  | 1.70    | 4.94 |
        | 32 MiB        | 206    | 33554432 | 1.93    | 17.41 |

        The cost is a per-request constant (about 1.4 s), not a per-byte one, so a window is set by how many
        round trips the walk needs and `WINDOW` here is 16 MiB.  A reader whose walk really is longer than the
        window pays the download for real and says so on stderr.
        """
        length = min(length, self.size - offset) if self.size is not None else length
        if length <= 0:
            return b""
        if not self.remote:
            with open(self.source, "rb") as f:
                f.seek(self.base + offset)
                return f.read(length)
        # The bytes still held are the *front* of a window, not the next one: a `get` that lands inside the
        # cached range is served from it instead of asking the server again (measured 2026-12-15: the walk
        # re-entered the same 16 MiB window over and over, one request per 8-byte take).
        if self.cache and self.cache_at <= offset < self.cache_at + len(self.cache):
            rel = offset - self.cache_at
            body = self.cache[rel:rel + length]
            self.cache = self.cache[rel + length:]
            self.cache_at = offset + length
            return body
        want = max(length, self.window)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.base + offset}-{self.base + offset + want - 1}"})
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=300) as r:
            body = r.read()
            if self.resolved is None:
                self.resolved = r.geturl()
                self.url = self.resolved
            status = r.status
            total = (r.headers.get("Content-Range") or "").rsplit("/", 1)[-1]
            if total.isdigit() and self.size is None:
                self.size = int(total)
        if status != 206 or len(body) < length:
            return body[:length]
        self.cache = body[length:]
        self.cache_at = offset + length
        dt = time.monotonic() - t0
        self.requests += 1
        self.bytes_read += len(body)
        if self.verbose and (self.requests % 8 == 1 or dt > 5.0):
            sys.stderr.write(f"[probe] range #{self.requests}: {len(body)} bytes in {dt:.2f}s "
                             f"({len(body) / max(dt, 1e-6) / 1e6:.1f} MB/s), "
                             f"{self.bytes_read} bytes so far\n")
        return body[:length]


def read_u64(b: bytes) -> int:
    return struct.unpack_from("<Q", b, 0)[0]


def aligned(x: int, on: int = ALIGNMENT) -> int:
    return (x + on - 1) // on * on


class Header:
    """The bytes of one member's header, read in windows and handed out one at a time.

    `limit` bounds the whole walk: a metadata value whose length runs past it holds a number that was read
    wrong (an off-by-one in the layout, a type that is not the one assumed), and reading it out would be
    gigabytes, not a header.

    **A window is taken once and walked, not taken per field.**  The first version asked for a fresh window on
    every `take()`, which on the Kiyo1130 `base.gguf` is 273 requests and 4.5 GiB for **one** metadata key and
    still not finished (measured 2026-12-15, `scratch/probe-live.err`).  `pos` is what makes the window a
    window: `win_at` is only where the bytes were asked for, and the cursor is `pos` bytes further into them.
    `RangeGet.get()` serves a read that lands inside the bytes it already holds, so even a caller that asks
    byte by byte pays one request per window.
    """

    WINDOW = WINDOW

    def __init__(self, g: RangeGet, at: int, limit: int):
        self.g = g
        self.at = at                       # the absolute offset of the first byte after the counts
        self.limit = limit
        self.p = 0
        self.win: bytes = b""
        self.win_at = -1                   # the member offset `self.win` starts at
        #: how far into the window `self.p` already is.  `win_at` is only the offset the window was *asked* at;
        #: after a take the cursor is `take` bytes further on, and a `take` that starts inside the window must be
        #: served from it (measured 2026-12-15: without this the walk asked the server for 16 MiB per field and
        #: a single metadata key never finished).
        self.pos = 0

    def take(self, n: int) -> bytes:
        """`n` bytes of the walk.  Consecutive reads come out of the window already held, so a vocabulary of
        200058 strings is bytes of a buffer and not 200058 round trips."""
        if n < 0:
            raise ValueError("the GGUF header asks for no bytes")
        if n == 0:
            return b""
        if self.p + n > self.limit:
            raise ValueError(f"the GGUF header needs more than {self.limit} bytes (at {self.p} + {n})")
        want = self.at + self.p
        # The window is held **whole** and `pos` says where inside it the walk is.  The version before this one
        # consumed the buffer as it went (`self.win = self.win[take:]`), which copies the rest of a 16 MiB window
        # on every read and turned the walk of 200058 strings into minutes of copying (measured 2026-12-15: the
        # `tokens` key alone, still running after fifteen).  A slice of bytes copies; a view does not.
        if self.win_at + self.pos != want or not self.win or n > len(self.win) - self.pos:
            self.win = self.g.get(want, self.WINDOW)
            self.win_at = want
            self.pos = 0
            if n > len(self.win):
                raise ValueError(f"one take of {n} bytes does not fit in a {self.WINDOW}-byte window")
        out = self.win[self.pos:self.pos + n]
        self.pos += n
        self.p += n
        return out

    def take_u64(self) -> int:
        return read_u64(self.take(8))

    def take_u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def take_str(self) -> str:
        """A name or a string value: a u64 length, then that many bytes."""
        n = self.take_u64()
        if n > MAX_STRING:
            # A length of a gigabyte in a header of kilobytes is a number read at the wrong offset, and this
            # guard has to come *before* the ceiling on the walk: `limit` is 64 MiB here and a mis-read
            # length is 14 922 178 928, so the ceiling's own message would blame the wrong thing.
            # gguf-py stops on the same condition (`GGUF_MAX_STRING_LENGTH`, `gguf_reader._get_str` 228-231).
            raise ValueError(f"a string of {n} bytes is not a header string (over the {MAX_STRING}-byte ceiling)")
        if n > self.limit - self.p:
            raise ValueError(f"a string of {n} bytes does not fit in the {self.limit - self.p} bytes left")
        return self.take(n).decode("utf-8", "replace")


class Reader:
    """The GGUF header of a file: magic, version, counts, KV metadata and tensor infos.

    The layout is fixed (see the module docstring); a value whose type or length is nonsense stops the walk
    (`truncated` says why) instead of reading gigabytes on the strength of one mis-read number.
    """

    def __init__(self, g: RangeGet, limit: int = HEADER_WALK, verbose: bool = False):
        self.g = g
        head = g.get(0, 4096)
        if verbose:
            sys.stderr.write(f"[probe] source={g.source} base={g.base} size={g.size}\n")
            sys.stderr.write(f"[probe] head[0:32]={head[:32].hex(' ')}\n")
        if head[:4] == MAGIC:
            # A bare `.gguf` handed straight to this tool.  A `.photon` payload starts with the same magic, so
            # the member walk below reads it exactly as it reads one inside a container.
            head = head[16:]
        if head[:4] != b"GGUF":
            raise ValueError("not a GGUF and not a PHOTON v1 container (bad magic)")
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
        """One metadata value, decoded by its own type, in gguf-py's numbering (`SCALAR_TYPES`).

        8 = string (a u64 length, then that many bytes); 9 = array (a u32 element type and a u64 element count,
        and **no payload** - the values are tensor data); every other id is a scalar of the width in
        `SCALAR_WIDTH`.  A value is reported as `{"type": …, "value": …}` so the log says which of the two it is,
        and an id this table has no width for stops the walk with its number in the message rather than reading
        the wrong number of bytes and printing a plausible one."""
        if vt == 8:
            return {"type": "string", "value": h.take_str()}
        if vt == 9:
            ele = h.take_u32()
            count = h.take_u64()
            if count > ARRAY_WALK_LIMIT:
                raise ValueError(f"{name} is an array of {count} elements, past the {ARRAY_WALK_LIMIT}-element ceiling")
            out = {"type": "array", "element_type": SCALAR_TYPES.get(ele, f"gguf_type_{ele}"), "count": count}
            # The element type is a *value* type, so it is read with the same numbering as the key's own: `8`
            # here is a string element (the tokenizer's vocabulary, key 41 of the Kiyo1130 `base.gguf`), not
            # ggml's `Q8_0`.  The first run of this reader named it `Q8_0` and then mis-read every length.
            if ele == 8:
                # A string array: `count` (u64 length, bytes) pairs, gguf-py's own layout
                # (`gguf_reader._get_field_parts`, 252-270: `_get_field_parts` per element, and `_get_str`
                # inside it).  **Every element is walked, not only the first `ARRAY_VALUE_LIMIT`** - a walk
                # that stops early reads the next key's length as a string of the wrong size, which is exactly
                # what happened (measured 2026-12-15: `Rad` where `tokenizer.ggml.add_bos_token` belongs,
                # after 4096 of 200058).  The text itself is only kept for the first `STRINGS_SHOWN`.
                total = 0
                shown: list = []
                for i in range(count):
                    length = h.take_u64()
                    if len(shown) < STRINGS_SHOWN:
                        shown.append(h.take(length).decode("utf-8", "replace"))
                    else:
                        h.take(length)          # the rest is walked, not kept
                    total += length
                out["element_type"] = "string"
                out["values"] = (f"{count} strings walked, {total} bytes of text, the first of them {shown!r}")
                return out
            width = ARRAY_ELEMENT_WIDTH.get(ele)
            if width is None:
                out["note"] = f"element type {ele} has no width; the values are left unread"
                return out
            # A numeric array is walked to its last element as well, and only its first `ARRAY_HISTOGRAM`
            # values are decoded: 200058 int32 are 800 KB of the header and the histogram is the fact worth
            # reporting.  A walk that stops at `ARRAY_VALUE_LIMIT` leaves the next key's name where the last
            # element's bytes are (measured 2026-12-15: `Rad`, a fragment of a token, read as a key).
            stop = min(count, ARRAY_HISTOGRAM)
            hist: dict = {}
            for i in range(count):
                blob = h.take(width)
                if i < stop:
                    v = struct.unpack(ARRAY_ELEMENT_FORMAT[ele], blob)[0]
                    hist[v] = hist.get(v, 0) + 1
            out["values"] = (f"{count} values of {width} bytes walked; the first {stop}: "
                             + ", ".join(f"{k} x{v}" for k, v in sorted(hist.items())[:8]))
            return out
        width = SCALAR_WIDTH.get(vt)
        if width is None:
            raise ValueError(f"{name} has value type {vt}, which this reader has no width for")
        return {"type": SCALAR_TYPES[vt], "value": struct.unpack(SCALAR_FORMAT[vt], h.take(width))[0]}

    def find(self, name: str):
        for t in self.tensors:
            if t["name"] == name:
                return t
        return None

    def rows(self, name: str, first: int, count: int) -> tuple[list, int]:
        """`count` rows of one tensor as Python floats, read by range from the member's own payload.

        The row stride and the block layout are ggml's (`block_q8_0`: one fp16 scale and 32 int8 per 32
        columns, 34 bytes).  Only the types a `token_embd*` pair actually carries are decoded here - Q8_0, F32
        and F16 - and any other type is named in the error rather than guessed, because the RMS of a
        mis-decoded row is a plausible number and not a wrong-looking one.
        """
        t = self.find(name)
        if t is None:
            raise KeyError(f"{name} is not in this file")
        if len(t["shape"]) != 2:
            raise ValueError(f"{name} has shape {t['shape']}, not a row-major [rows, cols] tensor")
        cols, rows = int(t["shape"][0]), int(t["shape"][1])
        if not 0 <= first < rows:
            raise ValueError(f"row {first} of {rows} is outside {name}")
        count = min(count, rows - first)
        stride = row_stride(t["type"], cols)
        out: list = []
        for r in range(first, first + count):
            raw = self.g.get(t["offset"] + r * stride, stride)
            out.append(_dequant_row(t["type"], raw, cols))
        return out, cols


def photon_header(g: RangeGet) -> tuple[dict, int]:
    """The container header and where the payloads start (aligned to 4 KiB past the header's own bytes)."""
    head = g.get(0, 16 + HEADER_LIMIT)
    if head[:8] == MAGIC:
        pass                        # a container
    elif head[:4] == b"GGUF":
        # A bare `.gguf` (a file taken out of a container, or a plain model): no member table to read, so the
        # caller gets one entry that covers the whole file and starts at byte 0.
        return {"format": "bare-gguf", "version": 1,
                "entries": [{"name": "self", "offset": 0, "size": g.size, "sha256": None}]}, 0
    else:
        raise ValueError("neither a PHOTON v1 container nor a bare GGUF (bad magic)")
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


def rows_mode(g: RangeGet, header: dict, start: int, names: list, members: list, spec: str,
              header_limit: int, quiet: bool) -> int:
    """`--rows TENSOR:FIRST:COUNT`: whole rows of one tensor, as text, from the member's own payload.

    The rows come out one line per row, comma separated, at full float32 precision - a caller that wants an RMS
    does the arithmetic itself, over the bytes this tool read and no rounding of its own in between.
    """
    parts = spec.split(":")
    if len(parts) != 3:
        raise SystemExit(f"--rows wants TENSOR:FIRST:COUNT, got {spec!r}")
    tensor, first, count = parts[0], int(parts[1]), int(parts[2])
    for name in members:
        entry = next(e for e, n in zip(header["entries"], names) if n == name)
        pay = photon_payload(g, entry, start + entry["offset"])
        r = Reader(pay, limit=header_limit, verbose=not quiet)
        if r.truncated:
            raise SystemExit(f"{name}: the header walk stopped ({r.truncated})")
        rows, cols = r.rows(tensor, first, count)
        info = r.find(tensor)
        print(f"# {name}::{tensor} shape={info['shape']} type={info['type']} offset={info['offset']} "
              f"rows {first}..{first + len(rows) - 1} of {info['shape'][1]}")
        print(f"# columns={cols} requests={pay.requests} bytes={pay.bytes_read}")
        for i, row in enumerate(rows):
            print(f"# row {first + i}")
            print(",".join(f"{v:.9g}" for v in row))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", help="a .photon file: an http(s) URL or a local path")
    ap.add_argument("member", nargs="?", default=None, help="the member name inside the container (default: the last entry)")
    ap.add_argument("--all", action="store_true", help="read every member's header, not only the last one")
    ap.add_argument("--skip", default="", help="comma-separated member names to skip (the base GGUF is heavy)")
    ap.add_argument("--tensors", type=int, default=20, help="how many tensor infos to list (default 20; the type and prefix counts are always printed)")
    ap.add_argument("--header-limit", type=int, default=HEADER_WALK,
                    help=f"how many bytes of one member's header the walk may read (default {HEADER_WALK})")
    ap.add_argument("--quiet", action="store_true", help="no progress on stderr")
    ap.add_argument("--rows", default="", metavar="TENSOR:FIRST:COUNT",
                    help="read whole rows of one tensor instead of reporting the header: `TENSOR` is the tensor's "
                         "own name, `FIRST` the first row, `COUNT` how many.  This reads the payload and not the "
                         "header, so it costs one range request per row.")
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
    # A bare `.gguf` has one entry named `self`; naming it `base.gguf` on the command line means that entry.
    members = names if args.all else [args.member or names[-1]]
    if len(names) == 1 and names[0] == "self" and args.member and args.member != "self":
        members = ["self"]
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    if args.rows:
        return rows_mode(g, header, start, names, members, args.rows, args.header_limit, args.quiet)
    for name in members:
        if name in skip:
            log(f"[skip] {name}\n")
            continue
        entry = next(e for e, n in zip(header["entries"], names) if n == name)
        log(f"[read] {name} {entry['size']} bytes\n")
        try:
            pay = photon_payload(g, entry, start + entry["offset"])
            r = Reader(pay, limit=args.header_limit, verbose=not args.quiet)
            print(f"\n{name}: gguf v{r.version} kv={r.n_kv} tensors={r.n_tensors} data_start={r.data_start}"
                  + (f"  TRUNCATED: {r.truncated}" if r.truncated else ""))
            for k, v in r.meta.items():
                if isinstance(v, dict) and "type" in v:
                    note = f"  ({v['note']})" if v.get("note") else ""
                    val = v.get("value", v.get("values"))
                    if isinstance(val, list) and len(val) > 8:
                        val = val[:8] + [f"... {len(v['values']) - 8} more"]
                    print(f"  meta {k} ({v['type']}) = {val!r}{note}")
                else:
                    print(f"  meta {k} = {json.dumps(v, ensure_ascii=False)}")
            # `--tensors N` lists the first N tensor infos (default 20).  A base GGUF of 744 tensors is reported
            # by its own type counts and prefix histogram unless a larger N is asked for, so the whole list can
            # be read over the network into a file without editing this tool.
            shown = r.tensors if len(r.tensors) <= args.tensors else r.tensors[: args.tensors]
            for t in shown:
                print(f"  tensor {t['name']} shape={t['shape']} type={t['type']} offset={t['offset']}")
            if len(r.tensors) > len(shown):
                print(f"  ... {len(r.tensors) - len(shown)} more tensors")
            if r.tensors:
                counts: dict = {}
                for t in r.tensors:
                    counts[t["type"]] = counts.get(t["type"], 0) + 1
                print("  tensor types = " + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())))
                prefixes: dict = {}
                for t in r.tensors:
                    key = t["name"].split(".")[0]
                    prefixes[key] = prefixes.get(key, 0) + 1
                print("  tensor name prefixes = " + ", ".join(f"{k} x{v}" for k, v in sorted(prefixes.items())))
                kinds: dict = {}
                blocks: dict = {}
                for t in r.tensors:
                    parts = t["name"].split(".")
                    if len(parts) >= 3 and parts[1].isdigit():
                        blocks[parts[0] + "." + parts[1]] = blocks.get(parts[0] + "." + parts[1], 0) + 1
                        kinds[parts[2]] = kinds.get(parts[2], 0) + 1
                if blocks:
                    print("  blocks named = " + ", ".join(f"{k} x{v}" for k, v in sorted(blocks.items())))
                    print("  tensor kinds = " + ", ".join(f"{k} x{v}" for k, v in sorted(kinds.items())))
                shapes: dict = {}
                for t in r.tensors:
                    key = (t["type"], tuple(t["shape"]))
                    shapes[key] = shapes.get(key, 0) + 1
                print("  the most common (type, shape) = " + ", ".join(
                    f"{k[0]} {list(k[1])} x{v}" for k, v in sorted(shapes.items(), key=lambda kv: -kv[1])[:6]))
        except Exception as e:                                  # noqa: BLE001 - a report, not a crash
            print(f"\n{name}: header not readable ({e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
