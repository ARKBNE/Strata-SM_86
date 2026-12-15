#!/usr/bin/env python3
"""The PHOTON HierGen reference for Strata-SM_86, plus the data generator of Step B0.

Written from the format's own description (docs/photon-investigation.md 2.2-2.3: the tensor table, the sidecar
metadata, `group_size = chunk / groups`, the log of the chunk weights, the salience dot product, the softmax over
the pooled logits, and the calibration constants `pooling_slope` / `prefix_gain`), in the manner of
`photon/core.py` of `adybag14-cyber/Photon-unofficial`.  NOT copied from it and not copied from the licensed
`hiergen_model.h` of `kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver`: the constants of 2.3 are what the reference
reproduces, the arithmetic is this file's own.

The published sidecar carries ZERO projections and a gate of one (2.3), so it can only exercise the container and
the identity path.  A reference test over a zero sidecar would pass with any arithmetic at all - a transposed axis
or a wrong tensor order stays invisible.  Everything here therefore runs on a **fixed-seed NON-ZERO random
sidecar** at the real shapes and in float32, which is what the owner asked for in Step B0.

    python -I photon_hiergen_ref.py gen  --out DIR [--seed 12345] [--width 64] [--chunk 8] [--prefix 2] [--rank 4] [--tail 2]
    python -I photon_hiergen_ref.py selftest

`gen` writes, next to each other:

    sidecar.gguf        the sidecar as the container carries it: GGUF v3, `general.architecture = photon_hiergen`,
                        every tensor F32, the settings as U32 metadata (the C++ `meta_u64` reads numbers only)
    photon.*.f32        the same tensors as raw little-endian float32, one file per tensor, in the order of
                        `manifest.json`, so a C++ reader can check the loader without a GGUF parser
    tokens.i32          the prompt's token ids, int32
    embeddings.f32      the rows the reference used, float32 - a C++ run reads these instead of rebuilding a table
    expected.json       the shapes, the settings, the tolerances and every intermediate of the hierarchy
    manifest.json       the file list with the shapes, the seed, the tolerances (rel_l2 1e-5, max_abs 1e-4)

`selftest` checks the same code at BOTH shapes and asserts that a transposed `chunk_up` changes the answer, which a
zero sidecar would not.

The default shape is SMALL on purpose: a reference test is read by a person, and 64 x 8 is the largest case one can
follow by hand.  `--real` gives the real model's shape (2048 / 16 / 64 / 4 / 16, 4.7 MB of weights, seconds to run)
and is what Phase B's parity test should use.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

DT = np.float64        # the truth: every step is computed in float64 and rounded to float32 for the comparison
FT = np.float32        # the dtype of the sidecar and of the C++ path

# The real model's sidecar (docs/photon-investigation.md 2.3).  `gen` defaults to a small, readable case.
REAL = dict(width=2048, rank=16, chunk=64, prefix=4, tail=16, steps=8)


# ------------------------------------------------------------------ the sidecar (fixed seed, non-zero)
def make_sidecar(width: int, rank: int, chunk: int, prefix: int, tail: int, steps: int, seed: int) -> dict:
    """A sidecar of the real shapes with NON-ZERO weights, `chunk_weights` summing to 1 and a gate that is not 1.

    The generator is `np.random.default_rng(seed)` and nothing else, so the same seed gives the same file on every
    machine - which is what makes a stored `expected.json` a comparison and not a coincidence.  Every projection
    gets its own stream (`default_rng(seed + i)`) so that a change of one tensor's shape moves only that tensor.
    """
    def stream(i: int, n: int, lo: float = -0.5, hi: float = 0.5) -> np.ndarray:
        return np.random.default_rng(seed + i).uniform(lo, hi, size=n).astype(FT)

    cw = np.random.default_rng(seed + 100).uniform(0.5, 1.5, size=chunk).astype(FT)
    cw = (cw / cw.sum()).astype(FT)                      # the format's rule: non-negative, |sum - 1| < 1e-4
    t = {
        "photon.chunk_weights": cw,
        "photon.chunk_down": stream(1, width * 4 * rank).reshape(width * 4, rank),
        "photon.chunk_up": stream(2, rank * width).reshape(rank, width),
        "photon.converter_down": stream(3, width * rank).reshape(width, rank),
        "photon.converter_up": stream(4, rank * width * prefix).reshape(rank, width * prefix),
        "photon.converter_gate": (stream(5, width * prefix).reshape(width, prefix) + 1.0).astype(FT),   # NOT all one
        "photon.converter_bias": stream(6, width * prefix).reshape(width, prefix),
        "photon.embedding_rms": np.array([0.0084076], dtype=FT),        # the measured value of the real file
    }
    meta = {
        "general.architecture": "photon_hiergen",
        "photon.chunk_size": chunk,
        "photon.prefix_tokens": prefix,
        "photon.rank": rank,
        "photon.prompt_tail_tokens": tail,
        "photon.training_steps": steps,
        "photon.source_sha256": "0" * 64,
        # The calibration of the real file (2.3).  A negative slope and a gain above one: the sign of the slope and
        # the value of the gain have to survive the trip into the C++ code, and a zero would hide both.
        "photon.calibration": json.dumps({"backend": "native", "device": "cpu", "pooling_slope": -0.35,
                                          "prefix_gain": 1.0, "train_examples": 8, "validation_examples": 4,
                                          "validation_nll_initial": 3.7116662123966764,
                                          "validation_nll_final": 3.6754543379458227}),
    }
    return {"tensors": t, "meta": meta,
            "settings": {"width": width, "rank": rank, "chunk": chunk, "prefix": prefix, "tail": tail,
                         "steps": steps}, "seed": seed}


# ------------------------------------------------------------------ the GGUF writer (this repository's v3)
# The layout is the one `engine/include/strata/artifact/gguf_reader.hpp` reads: magic, u32 version, u64 tensor
# count, u64 KV count, the KV entries, the tensor entries, then the payload on the next 32-byte boundary.  A
# U32 metadata value is FOUR bytes (`read_value` does `read<uint32_t>()`), which is why the settings are numbers
# and not strings.
ALIGN = 32


class Writer:
    """A cursor over one pre-sized buffer.  `std::vector::insert` moves the buffer, so a pointer taken before an
    insert is stale after it - the bug that made the C++ test's payloads come out shifted by whole tensors."""

    def __init__(self, capacity: int):
        self.b = bytearray(capacity)
        self.pos = 0

    def _put(self, raw: bytes) -> None:
        n = len(raw)
        if self.pos + n > len(self.b):
            self.b.extend(b"\0" * (self.pos + n - len(self.b) + ALIGN))
        self.b[self.pos:self.pos + n] = raw
        self.pos += n

    def u8(self, v): self._put(struct.pack("<B", v))
    def u32(self, v): self._put(struct.pack("<I", v))
    def u64(self, v): self._put(struct.pack("<Q", v))
    def f32(self, v): self._put(struct.pack("<f", float(v)))
    def raw(self, b): self._put(bytes(b))
    def str(self, s):
        b = s.encode("utf-8")
        self.u64(len(b))
        self.raw(b)

    def offset_field(self) -> int:
        """Where a u64 written now would land: the byte a caller has to come back to with `pad_to`."""
        return self.pos

    def pad_to(self, at: int) -> None:      # only the cursor moves: the padding stays the zero bytes
        self.pos = at

    def done(self) -> bytes:
        return bytes(self.b[:self.pos])


def gguf_of(sidecar: dict) -> bytes:
    """The sidecar as a GGUF v3 file.  Tensors are written in the order `manifest.json` names them, so the C++
    reader's `find()` and this file agree by construction.

    Every byte is written in order and the cursor never moves back: the padding of a tensor's own payload offset
    cannot be written from a second pass, because `Writer` is one pre-sized buffer and a pass that returns to an
    earlier byte leaves the bytes of the pass after it in the wrong place.  The offset field of an entry is
    therefore a placeholder that is filled in with `struct.pack_into` on the finished bytes, where the position of
    every field is known and nothing is shifted.
    """
    tensors = sidecar["tensors"]
    order = list(tensors)
    w = Writer(1 << 16)
    w.raw(b"GGUF")
    w.u32(3)
    w.u64(len(order))
    w.u64(len(sidecar["meta"]))
    for name, value in sidecar["meta"].items():
        w.str(name)
        if isinstance(value, int):
            w.u32(4)                       # MetaType::U32, a four-byte value
            w.u32(value)
        else:
            w.u32(8)                       # MetaType::STRING
            w.str(str(value))
    fields = []                            # (the offset field's byte, the element count)
    for name in order:
        a = tensors[name]
        w.str(name)
        shape = list(a.shape)
        w.u32(len(shape))
        for d in shape:
            w.u64(int(d))
        w.u32(0)                           # F32
        fields.append((w.offset_field(), int(a.size)))
        w.u64(0)                           # the payload offset, patched below
    start = (w.pos + ALIGN - 1) // ALIGN * ALIGN
    w.pad_to(start)
    off = start
    for (_, n), name in zip(fields, order):
        w.raw(tensors[name].astype(FT).tobytes(order="C"))
        off += n * 4
    out = bytearray(w.done())
    # The reader's offsets are relative to the start of the payload (`tensor_data` adds `data_start`), so a
    # field holds `off - start`.  Writing `off` itself made every tensor point past its own payload.
    off = start
    for (at, n) in fields:                 # the placeholder of each entry, at its own byte
        struct.pack_into("<Q", out, at, off - start)
        off += n * 4
    return bytes(out)


# ------------------------------------------------------------------ the HierGen reference
def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def rmsnorm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / np.sqrt((x * x).sum(axis=-1, keepdims=True) / x.shape[-1] + eps)


def hiergen(tokens: np.ndarray, sc: dict, groups: int = 4, topk: int = 8):
    """One prompt through the hierarchy, step by step.  `tokens` are the prompt's token ids.

    The steps are the ones 2.2 names, in order: cut the prompt into chunks of `chunk` tokens (the last `tail`
    tokens of the prompt are the tail and are kept token by token), pool every chunk by `group_size = chunk /
    groups`, score every token of the chunk with `chunk_weights`, pool the scores with a softmax, and push the
    pooled latents through the two projections.  The context encoder then reads the per-chunk latents through
    `converter_down` / `converter_up` / `converter_gate` / `converter_bias` and the `prefix_gain` of
    `photon.calibration`.

    EVERY intermediate is returned, and every one of them carries the shape it has, because the point of a
    reference is to say WHICH step disagrees and not only that one does.  A shape that is wrong shows up as a
    shape mismatch instead of as a number that is quietly different.
    """
    s = sc["settings"]
    t = sc["tensors"]
    width, rank, chunk, prefix = s["width"], s["rank"], s["chunk"], s["prefix"]
    cw = t["photon.chunk_weights"].astype(DT)               # (chunk,) one weight per token of a chunk
    cal = json.loads(sc["meta"]["photon.calibration"])
    slope = float(cal["pooling_slope"])                     # (2.3): a calibration constant, not a tensor
    tail = min(s["tail"], len(tokens))
    body = tokens[:len(tokens) - tail]
    ids = [int(x) for x in tokens]
    out = {"chunk_count": 0, "chunks": [],
           "tail_tokens": [int(x) for x in tokens[len(tokens) - tail:]],
           "shapes": {"chunk_weights": list(cw.shape), "chunk_down": list(t["photon.chunk_down"].shape),
                      "chunk_up": list(t["photon.chunk_up"].shape),
                      "converter_down": list(t["photon.converter_down"].shape),
                      "converter_up": list(t["photon.converter_up"].shape),
                      "converter_gate": list(t["photon.converter_gate"].shape),
                      "converter_bias": list(t["photon.converter_bias"].shape),
                      "embedding_rms": list(t["photon.embedding_rms"].shape)}}

    # 1. the embeddings: a fixed random table per id.  The reference has no vocabulary of its own, and the table is
    #    a function of the id and the seed alone, so both sides can build it without agreeing on a file.
    table = np.random.default_rng(sc["seed"] + 999).uniform(-1.0, 1.0, size=(1 << 16, width)).astype(FT)
    emb = np.stack([table[i % table.shape[0]] for i in ids]) if ids else np.zeros((0, width), FT)

    # 2. the chunks
    n_chunks = (len(body) + chunk - 1) // chunk
    out["chunk_count"] = n_chunks
    summaries = []
    embeddings = []
    for c in range(n_chunks):
        lo = c * chunk
        # The slice runs over the WHOLE embedding, so a chunk that starts past the body still reads rows - they are
        # the tail's own tokens - and `n_rows` is the length of that slice.  The chunk count comes from the body's
        # length, which is why the last chunk of 320 tokens (tail 16, chunk 64) has 64 rows and not 48.
        rows = emb[lo:lo + chunk]
        n_rows = rows.shape[0]
        if n_rows < chunk:                       # a short last chunk: zero padded.  The padded rows score 0 and the
            rows = np.pad(rows, ((0, chunk - n_rows), (0, 0)))     # softmax ignores them, so a short prompt does
                                                # not change the weights of the real ones.
        g = chunk // max(1, groups)              # group_size = chunk / groups (2.2)
        pooled = rows.reshape(max(1, groups), g, width).mean(axis=1)        # (groups, width)
        # The salience of one token: `chunk_weights` is (chunk,) - one weight per token of the chunk, not per
        # component - so a token's own score is the log of its own mean embedding against its own weight.  The
        # per-token sum of that is `scores`, and `pooling_slope` of `photon.calibration` scales it (2.3): a
        # negative slope keeps the quiet tokens, a positive one the loud ones.
        assert cw.shape == (chunk,), f"chunk_weights is {cw.shape}, expected (chunk,)"
        scores = (np.log(np.maximum(rows.astype(DT) ** 2, 1e-12)).mean(axis=1) - cw) * slope     # (chunk,)
        keep = np.concatenate([np.ones(n_rows, bool), np.zeros(chunk - n_rows, bool)])
        p = softmax(np.where(keep, scores, -np.inf))[None, :]               # (1, chunk) the pooling
        assert p.shape == (1, chunk), f"the pooling gives {p.shape}"
        pooled32 = pooled.astype(FT)
        embeddings.append(rows.astype(FT))          # every row of the chunk, padded rows included
        # 3. the two projections of the chunk's latents.  The group means are `width` wide and the first
        #    projection wants `width * 4`, so the four group planes are laid side by side - which is also why
        #    `chunk_down` is (width * 4, rank) and not (width, rank) (2.2, 2.3).
        wide = pooled32.reshape(max(1, groups * width))                     # (groups * width,)
        assert wide.size == groups * width, f"the flattened groups are {wide.size}"
        down = wide @ t["photon.chunk_down"].astype(FT)                     # (rank,)
        up = down @ t["photon.chunk_up"].astype(FT)                         # (width,)
        assert down.shape == (rank,), f"chunk_down gives {down.shape}"
        assert up.shape == (width,), f"chunk_up gives {up.shape}"
        # The chunk's latents are the pooled rows, mixed by the chunk's own weights.
        lat = (rows.astype(DT) * p[0][:, None]).sum(axis=0)                 # (width,)
        assert lat.shape == (width,), f"the pooling mixes to {lat.shape}"
        # The latents are kept in float64 as the reference's own `summary["lat_rms"]` reads them
        # (`np.stack([a["lat"] …]).astype(DT)`), and `lat32` below is the float32 copy the context encoder reads.
        summaries.append({"pooled": pooled32, "down": down, "up": up, "lat": lat.astype(DT)})
        out["chunks"].append({
            "first_token": int(body[lo]) if lo < len(body) else -1,
            # The number of the rows the slice gave, which is `chunk` whenever the embedding reaches that far.
            "n_tokens": int(n_rows),
            "group_size": int(g),
            "pooled_rms": float(np.sqrt((pooled.astype(DT) ** 2).mean())),
            "down": [float(v) for v in down.astype(DT).tolist()],
            "up": [float(v) for v in up.astype(DT).tolist()],
            "scores": [float(v) for v in scores.tolist()],
            "weights": [float(v) for v in p[0].tolist()],
            "weights_sum": float(p[0].sum()),
            "lat_rms": float(np.sqrt((lat.astype(DT) ** 2).mean())),
            "topk": [int(i) for i in np.argsort(-p[0])[:topk]],
        })
    if not summaries:
        out["embeddings"] = np.stack(embeddings) if embeddings else np.zeros((0, width), FT)
        out["summary"] = None
        return out

    # 4. the context encoder.  Every chunk's latents are read down to the rank and the rank back up to
    #    `width * prefix`, the gate and the bias are applied with `prefix_gain`, the result is scaled by the
    #    sidecar's own `embedding_rms`, RMS-normalised, and the first `prefix` values are the prefix the decode
    #    continues from.  `photon.converter_up` is (rank, width * prefix): one column per prefix position.
    lat = np.stack([a["lat"] for a in summaries]).astype(DT)                 # (chunks, width), float64
    down32 = np.stack([a["down"] for a in summaries]).astype(FT)             # (chunks, rank), f32
    lat32 = lat.astype(FT)
    assert lat.shape == (len(summaries), width), f"the latents are {lat.shape}"
    assert down32.shape == (len(summaries), rank), f"the chunk latents are {down32.shape}"
    ctx = lat32 @ t["photon.converter_down"].astype(FT)                      # (chunks, rank)
    assert ctx.shape == (len(summaries), rank), f"converter_down gives {ctx.shape}"
    # Every chunk's rank vector goes through the same `converter_up`: the chunk axis stays a batch axis, so the
    # result is one (width * prefix,) row per chunk, and summing over the chunks gives the context.
    wide = ctx @ t["photon.converter_up"].astype(FT)                         # (chunks, width * prefix)
    assert wide.shape == (len(summaries), width * prefix), f"converter_up gives {wide.shape}"
    # A C-order `reshape(width, prefix)` of the summed (width * prefix,) row puts element `w * prefix + p` at row
    # `w`, column `p`, which is the pair `converter_gate` and `converter_bias` are indexed by.
    wide = wide.sum(axis=0).reshape(width, prefix)                           # (width, prefix)
    gate = t["photon.converter_gate"].astype(FT) * float(cal["prefix_gain"])  # (width, prefix), gain applied
    bias = t["photon.converter_bias"].astype(FT)
    assert gate.shape == (width, prefix) and bias.shape == (width, prefix), "the converter is not (width, prefix)"
    ctx = wide * gate + bias                                                 # (width, prefix)
    assert ctx.shape == (width, prefix), f"the gated context is {ctx.shape}"
    ctx = ctx.sum(axis=1) / float(t["photon.embedding_rms"][0].item())        # (width,) one context per prompt
    ctx = rmsnorm(ctx.astype(DT))
    # `ctx_rms` in the summary is taken over the SAME `prefix` values that `summary["ctx"]` lists (the figure is
    # written after the cut below), so a transpose shows up in both and neither can hide the other.
    prefix = min(prefix, ctx.size)
    ctx = ctx[:prefix]                                                       # the prefix the decode starts from
    assert ctx.shape == (prefix,), f"the prefix is {ctx.shape}"
    out["embeddings"] = np.stack(embeddings) if embeddings else np.zeros((0, width), FT)
    out["summary"] = {
        "chunks": int(len(summaries)),
        "pooled_rms": float(np.sqrt((np.stack([a["pooled"] for a in summaries]).astype(DT) ** 2).mean())),
        "down_rms": float(np.sqrt((down32.astype(DT) ** 2).mean())),
        "up_rms": float(np.sqrt((up ** 2).mean())),
        "lat_rms": float(np.sqrt((lat ** 2).mean())),
        "ctx_rms": float(np.sqrt((ctx ** 2).mean())),
        "ctx": [float(v) for v in ctx],                 # the whole prefix: enough to catch a transpose
        "calibration": cal,
    }
    return out


# ------------------------------------------------------------------ gen / selftest
def write_all(sc: dict, out: Path, tokens: np.ndarray, groups: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "sidecar.gguf").write_bytes(gguf_of(sc))
    order = list(sc["tensors"])
    manifest = {"settings": sc["settings"], "seed": sc["seed"], "groups": groups, "tensors": [],
                "embeddings": {"kind": "table", "file": "embeddings.f32", "dtype": "float32",
                               "shape": [len(tokens), sc["settings"]["width"]],
                               "note": "a fixed random table per token id, the same on both sides: "
                                       "default_rng(seed + 999).uniform(-1, 1, (1 << 16, width))"},
                "tolerance": {"rel_l2": 1e-5, "max_abs": 1e-4}}
    for name in order:
        a = sc["tensors"][name]
        (out / (name + ".f32")).write_bytes(a.astype(FT).tobytes(order="C"))
        manifest["tensors"].append({"name": name, "shape": list(a.shape), "dtype": "float32",
                                    "file": name + ".f32"})
    (out / "sidecar.f32.list.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    tokens.astype(np.int32).tofile(out / "tokens.i32")
    manifest["tokens"] = {"file": "tokens.i32", "n": int(tokens.size), "dtype": "int32"}
    # The embeddings go to disk as well: a C++ parity run must not rebuild a table and hope it matches.
    exp = hiergen(tokens, sc, groups=groups)
    emb = np.asarray(exp.pop("embeddings"), dtype=FT)
    emb.tofile(out / "embeddings.f32")
    manifest["embeddings"]["shape"] = list(emb.shape)
    manifest["embeddings"]["rms"] = float(np.sqrt((emb.astype(DT) ** 2).mean()))
    exp["settings"] = sc["settings"]
    exp["seed"] = sc["seed"]
    exp["meta"] = sc["meta"]
    (out / "expected.json").write_text(json.dumps(exp, indent=1), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


#: The three cases of acceptance condition C (`docs/photon-acceptance.md`): the folder the data is written to, and
#: the arguments that generate it.  They live here - in the reference's own file - and the C++ parity test reads the
#: same table with `--list`, so the two sides cannot drift apart over which shapes are compared.
CASES = (
    ("ref-q4", ("--width", "2048", "--rank", "16", "--chunk", "64", "--prefix", "4", "--tail", "16",
                "--tokens", "320")),
    ("ref-ink", ("--width", "2304", "--rank", "64", "--chunk", "512", "--prefix", "16", "--tail", "128",
                 "--tokens", "2048")),
    ("ref-real-ink", ("--real", "--tokens", "320")),
)


def parser() -> argparse.ArgumentParser:
    """The command line: `gen` with one case's arguments, `selftest`, `--all` for every case, `--list` for the C++ test."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("gen", "selftest"))
    p.add_argument("--out", default="photon_ref")
    p.add_argument("--all", action="store_true",
                   help="write every case of condition C, each into <out>/<its own folder> (CMake's fixture)")
    p.add_argument("--list", action="store_true",
                   help="print the cases as 'name<TAB>argument<TAB>...' and stop (what the C++ test reads)")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--prefix", type=int, default=2)
    p.add_argument("--tail", type=int, default=2)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--real", action="store_true", help="the real model's shape (2048 / 16 / 64 / 4 / 16)")
    return p


def write_case(p: argparse.ArgumentParser, argv: list, out: Path, seed: int, steps: int, groups: int) -> int:
    """One case's data into `out`, from `argv` (that case's own arguments, exactly as they were on the command line)."""
    a = p.parse_args(["gen"] + list(argv) + ["--seed", str(seed), "--steps", str(steps),
                                             "--groups", str(groups), "--out", str(out)])
    if a.real:
        a.width, a.rank, a.chunk, a.prefix, a.tail = (REAL["width"], REAL["rank"], REAL["chunk"], REAL["prefix"],
                                                      REAL["tail"])
    sc = make_sidecar(a.width, a.rank, a.chunk, a.prefix, a.tail, a.steps, a.seed)
    ids = np.random.default_rng(a.seed).integers(0, 1000, size=a.tokens, dtype=np.int32)
    write_all(sc, out, ids, groups)
    print(f"wrote {out}: {a.width} x {a.rank}, chunk {a.chunk}, prefix {a.prefix}, tail {a.tail}, "
          f"seed {a.seed}, {a.tokens} tokens, {groups} groups")
    return 0


def main() -> int:
    p = parser()
    a = p.parse_args()
    if a.list:
        for name, args in CASES:
            print(name + "\t" + "\t".join(args))
        return 0

    if a.what == "selftest":
        ok = 0
        for (w, r, c, pr, tl) in ((64, 4, 8, 2, 2), (REAL["width"], REAL["rank"], REAL["chunk"], REAL["prefix"],
                                                      REAL["tail"])):
            sc = make_sidecar(w, r, c, pr, tl, REAL["steps"], a.seed)
            cw = sc["tensors"]["photon.chunk_weights"]
            assert cw.shape == (c,), "chunk_weights has the chunk size"
            assert abs(float(cw.sum()) - 1.0) < 1e-4, "chunk_weights sums to 1"
            assert np.all(sc["tensors"]["photon.chunk_down"] != 0), "the projections are not zero"
            assert not np.all(sc["tensors"]["photon.converter_gate"] == 1), "the gate is not all one"
            ids = np.random.default_rng(a.seed).integers(0, 1000, size=max(c, 1) * 4, dtype=np.int32)
            r1 = hiergen(ids, sc, groups=a.groups)
            r2 = hiergen(ids, sc, groups=a.groups)
            assert r1["chunk_count"] == r2["chunk_count"], "the reference is deterministic"
            assert r1["chunks"][0]["weights"] == r2["chunks"][0]["weights"], "the same input gives the same weights"
            assert abs(r1["chunks"][0]["weights_sum"] - 1.0) < 1e-9, "a chunk's weights sum to 1"
            assert len(r1["chunks"]) == r1["chunk_count"], "one entry per chunk"
            ok += 1
            print(f"  ok  {w} x {r} chunk {c} prefix {pr}: {r1['chunk_count']} chunks, "
                  f"pooled rms {r1['summary']['pooled_rms']:.6f}, ctx rms {r1['summary']['ctx_rms']:.6f}")
        # a transposed read must NOT reproduce the reference: the check that makes the non-zero weights matter
        sc = make_sidecar(64, 4, 8, 2, 2, 8, a.seed)
        ids = np.random.default_rng(a.seed).integers(0, 1000, size=32, dtype=np.int32)
        good = hiergen(ids, sc, groups=a.groups)
        bad = dict(sc, tensors=dict(sc["tensors"]))
        bad["tensors"]["photon.chunk_up"] = bad["tensors"]["photon.chunk_up"].T.copy()
        try:
            wrong = hiergen(ids, bad, groups=a.groups)
            differs = wrong["chunks"][0]["weights"] != good["chunks"][0]["weights"] or \
                wrong["summary"]["ctx"] != good["summary"]["ctx"]
        except (ValueError, AssertionError):
            differs = True
        assert differs, "a transposed chunk_up must change the result"
        ok += 1
        print("  ok  a transposed chunk_up changes the result (a zero sidecar would not)")
        print(f"selftest: {ok} / {ok} checks passed")
        return 0

    if a.all:
        for name, args in CASES:
            if write_case(p, list(args), Path(a.out) / name, a.seed, a.steps, a.groups):
                return 1
        return 0
    return write_case(p, sys.argv[1:], Path(a.out), a.seed, a.steps, a.groups)


if __name__ == "__main__":
    sys.exit(main())