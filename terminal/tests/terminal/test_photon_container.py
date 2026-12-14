"""The `.photon` v1 header reader: the layout of `engine/include/strata/photon/photon_file.hpp`, in Python.

The tests build their own containers byte by byte (no fixture file, no network), so they fail when the Python reader
and the C++ reader ever disagree on the magic, the length, the alignment or the JSON keys.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import pytest

from strata_control import photon_container as pc

MAGIC = b"PHOTON1\n"


def container(header: dict, members: list = (), *, align: int = 4096) -> bytes:
    """A `.photon` v1 container: magic, u64 header length, JSON, padding to the alignment, then the members."""
    body = json.dumps(header, ensure_ascii=False).encode("utf-8")
    head = MAGIC + struct.pack("<Q", len(body)) + body
    head += b"\0" * (-len(head) % align)
    payload = b""
    for name, size in members:
        payload += b"\x00" * (-len(payload) % align) + bytes([len(name) % 251 or 7]) * size
    return head + payload


def published_header() -> dict:
    """The header of Kiyo1130/Inkling2-mini-unlock-PHOTON as it was read on 2026-12-14 (docs §2.6)."""
    return {
        "format": "photon-container",
        "version": 1,
        "entries": [
            {"name": "base.gguf", "offset": 0, "size": 17629760704, "sha256": "AA"},
            {"name": "hierarchy.gguf", "offset": 17629761536, "size": 13283328, "sha256": "0cb860cc"},
        ],
        "runtime": {
            "format": "photon-hiergen-portable-v1",
            "source": {"architecture": "inkling2_loop", "path": "base.gguf", "width": 2304,
                       "embedding_rows": 201024, "embedding_type": "q8_0", "tensor_count": 744},
            "hierarchy": {"weights": "hierarchy.gguf", "source_sha256": "aa", "weights_sha256": "0cb860cc",
                          "chunk_size": 512, "prefix_tokens": 16, "training_steps": 112,
                          "prompt_tail_tokens": 128, "retrieval_tokens": 32},
        },
    }


def test_a_published_container_names_its_members_and_family():
    h = pc.parse_header(container(published_header(), [("base.gguf", 64), ("hierarchy.gguf", 32)]), path="x.photon")
    assert h.architecture == "inkling2_loop"
    assert h.family == "inkling-2-mini"
    assert [m.name for m in h.members] == ["base.gguf", "hierarchy.gguf"]
    assert h.members[0].size == 17629760704 and h.members[0].sha256 == "aa"      # the pinned digest, lower-cased
    assert h.base.name == "base.gguf" and h.sidecar.name == "hierarchy.gguf"
    assert h.hierarchy["chunk_size"] == 512 and h.hierarchy["prefix_tokens"] == 16
    assert h.bytes_total == 17629760704 + 13283328


def test_every_architecture_strata_runs_is_mapped():
    for arch in ("inkling2", "inkling2_loop", "inkling2_loop_text"):
        assert pc.family_of(arch) == "inkling-2-mini"
    assert pc.family_of("qwen4exp") == "qwen4-35b-a3b"
    assert pc.family_of("qwen4exp ") == "qwen4-35b-a3b"                          # a stray space in a paste
    for unknown in ("", "llama", "qwen3moe", None, 7):
        assert pc.family_of(unknown) is None


def test_an_unknown_architecture_leaves_the_family_none_but_the_members_readable():
    h = pc.parse_header(container({**published_header(), "runtime": {
        **published_header()["runtime"], "source": {"architecture": "llama", "path": "base.gguf"}}}))
    assert h.architecture == "llama" and h.family is None
    assert h.base.name == "base.gguf"                                             # the caller decides, not this module


def test_the_runtime_names_a_member_that_is_not_there_is_refused():
    header = published_header()
    header["entries"] = [header["entries"][0]]                                    # no hierarchy.gguf
    with pytest.raises(pc.PhotonHeaderError) as exc:
        pc.parse_header(container(header))
    assert "hierarchy.gguf" in str(exc.value)


def test_a_wrong_magic_is_one_plain_sentence():
    with pytest.raises(pc.PhotonHeaderError) as exc:
        pc.parse_header(b"PHOTON2\n" + struct.pack("<Q", 10) + b"{}")
    assert "PHOTON1" in str(exc.value)


def test_a_truncated_header_is_refused():
    body = json.dumps(published_header()).encode("utf-8")
    with pytest.raises(pc.PhotonHeaderError) as exc:
        pc.parse_header(MAGIC + struct.pack("<Q", len(body)) + body[: len(body) // 2])
    assert "truncated" in str(exc.value)


def test_a_header_length_outside_the_limit_is_refused():
    with pytest.raises(pc.PhotonHeaderError) as exc:
        pc.parse_header(MAGIC + struct.pack("<Q", pc.HEADER_LIMIT + 1) + b"{}")
    assert "outside" in str(exc.value)


def test_a_header_that_is_not_json_is_refused():
    body = b"not json at all, really"
    with pytest.raises(pc.PhotonHeaderError) as exc:
        pc.parse_header(MAGIC + struct.pack("<Q", len(body)) + body)
    assert "not JSON" in str(exc.value)


def test_a_header_without_a_member_table_is_refused():
    with pytest.raises(pc.PhotonHeaderError) as exc:
        pc.parse_header(container({"version": 1, "entries": [], "runtime": {"source": {}}}))
    assert "member table" in str(exc.value)


def test_a_header_without_a_runtime_block_keeps_its_members():
    h = pc.parse_header(container({"version": 1, "entries": [{"name": "other.gguf", "offset": 0, "size": 8}],
                                   "runtime": {}}))
    assert h.members[0].name == "other.gguf" and h.family is None
    assert h.base is None and h.sidecar is None        # nothing names them, and no member does either
    assert h.bytes_total == 8


def test_the_member_plan_counts_what_is_already_on_the_disk(tmp_path):
    entries = [{"name": "base.gguf", "offset": 0, "size": 4096}, {"name": "hierarchy.gguf", "offset": 4096, "size": 4096}]
    h = pc.parse_header(container({**published_header(), "entries": entries}))
    (tmp_path / "hierarchy.gguf").write_bytes(b"\0" * 4096)                       # one member already there
    (tmp_path / "base.gguf.part").write_bytes(b"\0" * 1000)                       # one partially downloaded
    plan = {row["member"].name: row for row in pc.member_plan(h, tmp_path)}
    assert plan["hierarchy.gguf"]["todo"] == 0 and plan["hierarchy.gguf"]["path"].name == "hierarchy.gguf"
    assert plan["base.gguf"]["have"] == 1000 and plan["base.gguf"]["todo"] == 4096 - 1000
    assert plan["base.gguf"]["path"] == tmp_path / "base.gguf"


def written(header: dict, payload: bytes) -> bytes:
    """The bytes of a container: the header exactly as it is written, padded, then the payload."""
    body = json.dumps(header, ensure_ascii=False).encode("utf-8")
    head = pc.MAGIC + struct.pack("<Q", len(body)) + body
    return head + b"\0" * (pc.photon_align(len(head)) - len(head)) + payload


def test_a_member_is_cut_out_at_its_own_offset(tmp_path):
    entries = [{"name": "base.gguf", "offset": 0, "size": 4096},
               {"name": "hierarchy.gguf", "offset": 4096, "size": 8192}]
    header = {**published_header(), "entries": entries}
    box = tmp_path / "sample.photon"
    box.write_bytes(written(header, b"B" * 4096 + b"H" * 8192))      # base at 0, hierarchy at 4096
    h = pc.read_header_file(box)
    assert h.header_bytes == pc.photon_align(len(pc.MAGIC) + 8 + len(h.header_json.encode("utf-8")))
    out = tmp_path / "hierarchy.gguf"
    assert pc.extract_member(box, h, "hierarchy.gguf", out) == 8192
    assert out.read_bytes() == b"H" * 8192                    # the member starts at header + its own offset
    out2 = tmp_path / "base.gguf"
    assert pc.extract_member(box, h, "base.gguf", out2) == 4096
    assert out2.read_bytes() == b"B" * 4096
    with pytest.raises(pc.PhotonHeaderError):
        pc.extract_member(box, h, "nope.gguf", tmp_path / "x")


def test_a_short_container_refuses_a_member_that_is_not_whole_in_it(tmp_path):
    header = published_header()
    header["entries"] = [{"name": "base.gguf", "offset": 0, "size": 100}]
    header["runtime"]["hierarchy"].pop("weights")               # nothing names a sidecar this container does not have
    box = tmp_path / "short.photon"
    box.write_bytes(written(header, b"B" * 40))
    h = pc.read_header_file(box)
    with pytest.raises(pc.PhotonHeaderError) as exc:
        pc.extract_member(box, h, "base.gguf", tmp_path / "base.gguf")
    assert "100" in str(exc.value)


def test_setup_reads_a_container_and_takes_its_members_out(tmp_path):
    """The setup half, driven through its own functions: `--photon` reads the header, `photon_fetch` cuts the members."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    entries = [{"name": "base.gguf", "offset": 0, "size": 4096},
               {"name": "hierarchy.gguf", "offset": 4096, "size": 8192}]
    header = {**published_header(), "entries": entries}
    box = tmp_path / "sample.photon"
    box.write_bytes(written(header, b"B" * 4096 + b"H" * 8192))
    info = S.photon_read(str(box))
    assert info["family"] == "inkling-2-mini"
    assert info["header"].base.name == "base.gguf"

    seen: list = []
    got = S.photon_fetch(None, tmp_path / "out", info,
                         download=lambda url, dst, what=None, expect=None: seen.append(dst.name))
    assert seen == [], "a container on the disk is read where it is: nothing is downloaded for it"
    assert got["base"].read_bytes() == b"B" * 4096
    assert got["sidecar"].read_bytes() == b"H" * 8192
    assert got["base"].name == "base.gguf" and got["sidecar"].name == "hierarchy.gguf"


def test_a_container_on_the_internet_is_downloaded_whole_first(tmp_path):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S
    entries = [{"name": "base.gguf", "offset": 0, "size": 4096},
               {"name": "hierarchy.gguf", "offset": 4096, "size": 8192}]
    header = {**published_header(), "entries": entries}
    raw = written(header, b"B" * 4096 + b"H" * 8192)
    h = pc.parse_header(raw)
    info = {"url": "https://hf.co/owner/repo/resolve/main/sample.photon", "header": h}
    out = tmp_path / "out"
    seen: list = []

    def fake_download(url, dst, what=None, expect=None):
        seen.append((url, expect))
        Path(dst).write_bytes(raw)

    got = S.photon_fetch(None, out, info, download=fake_download)
    assert seen == [(info["url"], (h.header_bytes + 4096 + 8192, None))], "the whole container, its own size as the pin"
    assert (out / "sample.photon").is_file(), "the container itself lands beside the members"
    assert got["base"].read_bytes() == b"B" * 4096
    assert got["sidecar"].read_bytes() == b"H" * 8192


def test_the_alignment_matches_the_cpp_reader():
    assert pc.photon_align(0) == 0 and pc.photon_align(1) == 4096
    assert pc.photon_align(4096) == 4096 and pc.photon_align(4097) == 8192
    assert pc.ALIGNMENT == 4096 and pc.HEADER_LIMIT == 128 * 1024
    assert pc.MAGIC == MAGIC