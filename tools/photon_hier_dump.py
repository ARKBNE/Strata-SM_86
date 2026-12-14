"""tools/photon_hier_dump.py - dump one PHOTON container's `hierarchy.gguf` header (and optionally the
tensor values) over HTTP range requests, without downloading the whole container.

    python -X utf8 tools/photon_hier_dump.py <url|path> [--out DIR] [--values]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from photon_probe import (Reader, RangeGet, photon_header, photon_payload)  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source")
    ap.add_argument("--out", default="")
    ap.add_argument("--values", action="store_true", help="read every tensor's raw bytes into <name>.f32")
    args = ap.parse_args()

    g = RangeGet(args.source)
    header, start = photon_header(g)
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    rt = header.get("runtime", {})
    print("format", header.get("format"), "version", header.get("version"))
    print("runtime.format =", rt.get("format"))
    print("runtime.source =", json.dumps(rt.get("source", {}), ensure_ascii=False))
    print("runtime.hierarchy =", json.dumps(rt.get("hierarchy", {}), ensure_ascii=False))
    print("runtime.compatibility =", json.dumps(rt.get("compatibility", {}), ensure_ascii=False))
    if "calibration" in rt:
        print("runtime.calibration =", json.dumps(rt["calibration"], ensure_ascii=False))
    if out:
        (out / "container-header.json").write_text(json.dumps(header, indent=1, ensure_ascii=False), encoding="utf-8")

    for e in header["entries"]:
        print("entry", e["name"], e["offset"], e["size"], e.get("sha256"))
        if not e["name"].endswith("hierarchy.gguf"):
            continue
        print("  -> payload reader at absolute", start + e["offset"], "(entry offset", e["offset"], ")")
        pay = photon_payload(g, e, start + e["offset"])
        head = pay.get(0, 65536)
        if out:
            (out / (e["name"] + ".head-64k.bin")).write_bytes(head)
        print("  head bytes:", " ".join(f"{b:02x}" for b in head[:48]))
        print("  head ascii:", "".join(chr(b) if 32 <= b < 127 else "." for b in head[:48]))
        r = Reader(pay, limit=1 << 20, verbose=True)
        print(f"\n{e['name']}: gguf v{r.version} kv={r.n_kv} tensors={r.n_tensors} "
              f"data_start={r.data_start}" + (f"  TRUNCATED: {r.truncated}" if r.truncated else ""))
        if r.truncated:
            print("  meta read so far:", list(r.meta))
            for k, v in r.meta.items():
                s = repr(v)
                print("   meta", k, "=", s[:200])
            for t in r.tensors:
                print(f"   tensor {t['name']} shape={t['shape']} type={t['type']} offset={t['offset']}")
            continue
        for k, v in r.meta.items():
            print("  meta", k, "=", v if not isinstance(v, list) or len(v) < 40 else f"[{len(v)}] {v[:8]}...")
        for t in r.tensors:
            print(f"  tensor {t['name']} shape={t['shape']} type={t['type']} offset={t['offset']}")
        if out:
            (out / "hierarchy-header.json").write_text(
                json.dumps({"meta": {k: (v if not isinstance(v, list) or len(v) < 200 else v[:200]) for k, v in r.meta.items()},
                            "tensors": r.tensors, "data_start": r.data_start, "version": r.version},
                           indent=1, ensure_ascii=False), encoding="utf-8")
        if args.values and out:
            blob = photon_payload(g, e, start + e["offset"])
            for t in r.tensors:
                n = 1
                for d in t["shape"]:
                    n *= int(d)
                data = blob.get(t["offset"], n * 4)
                (out / (t["name"] + ".f32")).write_bytes(data)
                print("  wrote", t["name"], len(data), "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())