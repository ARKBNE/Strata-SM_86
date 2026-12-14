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


def _install_run(tmp_path, monkeypatch):
    """Drive `install_inkling2` the way `--photon FILE --family inkling-2-mini` does, with every step that needs a
    PC, an engine or the network stubbed: returns (the run's args object, {"cfg": the config it wrote})."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    entries = [{"name": "base.gguf", "offset": 0, "size": 4096},
               {"name": "hierarchy.gguf", "offset": 4096, "size": 8192}]
    box = tmp_path / "sample.photon"
    box.write_bytes(container({**published_header(), "entries": entries}, [("base.gguf", 4096), ("hierarchy.gguf", 8192)]))
    h = pc.parse_header(box.read_bytes())
    info = {"url": str(box), "header": h, "family": "inkling-2-mini",
            "members": {m.name: m for m in (h.base, h.sidecar) if m is not None}}

    class A:
        photon = str(box)
        model = S.PHOTON_BUILD
        family = "inkling-2-mini"
        yes = no_start = check = inspect = False
        context = None
        vision = "no"
        parallel = None
        kv = None
        gguf_dir = None
        models_dir = None
        data_dir = None
        gpu = None
        host = api_key = browser = None
        port = 8099
        backend = "cuda"
        drafter = None
        custom_label = None
        _roles = None

    written: dict = {}

    def stop(*args, **kw):
        raise AssertionError(f"setup asked a question it should not have: {args}")

    a = A()
    monkeypatch.setattr(S, "photon_fetch", lambda aa, folder, i=None, **kw: _plain_fetch(i, Path(folder)))
    monkeypatch.setattr(S, "engine_step", lambda *args, **kw: (None, tmp_path / "engine", {"component": "missing"}, [], {"index": 0}, None))
    monkeypatch.setattr(S, "inkling_fetch", lambda aa, name, folder, own: folder / name)
    monkeypatch.setattr(S, "inkling_fetch_dflash2", lambda aa, folder, own: None)
    monkeypatch.setattr(S, "inkling_tokenizer_dir", lambda *args, **kw: tmp_path / "tok")
    monkeypatch.setattr(S, "pip_install", lambda *args, **kw: None)
    monkeypatch.setattr(S, "data_folder_for", lambda aa: (tmp_path, []))
    monkeypatch.setattr(S, "runtime_packages", lambda: [])
    monkeypatch.setattr(S, "free_gb", lambda p: 400.0)
    monkeypatch.setattr(S, "home", lambda: tmp_path)
    monkeypatch.setattr(S, "start",
                        lambda cfg_path, port, *args, **kw: (written.update(cfg=json.loads(Path(cfg_path).read_text(encoding="utf-8-sig"))), 0)[1])
    monkeypatch.setattr(S, "gpu_name", lambda g: "a card")
    monkeypatch.setattr(S, "effective_vram_gb", lambda g: 24.0)
    monkeypatch.setattr(S, "inkling_pc", lambda gpu, ram: (24.0, 64.0, False, False, "sm_86"))
    monkeypatch.setattr(S, "inkling_plan_extra", lambda gpu: {})
    monkeypatch.setattr(S, "inkling_plan_kv", lambda aa, backend: {})
    monkeypatch.setattr(S, "engine_exe", lambda eng: "strata-inkling.exe")
    monkeypatch.setattr(S, "write_run_script", lambda tag, cfg_path, port, browser: Path(cfg_path).with_suffix(".cmd"))
    monkeypatch.setattr(S, "_multi_gpu_cards", lambda *args, **kw: [])
    monkeypatch.setattr(S, "inkling_picture_reader", lambda *args, **kw: None)
    monkeypatch.setattr(S, "inkling_expert_flags", lambda *args, **kw: [])
    monkeypatch.setattr(S, "ask", stop)

    S._PHOTON.clear()
    S._PHOTON.update(info)
    S._PHOTON["tag"] = "inkling-2-mini-photon-sample"
    S._PHOTON["box"] = box.name
    S._PHOTON["folder"] = tmp_path / "models" / "inkling-2-mini"
    assert S.install_inkling2(a, "inkling-2-mini", {"index": 0, "name": "a card", "vram_gb": 24.0},
                              False, None, 13, [], 8099, 64.0, None) == 0
    return a, written


def _plain_fetch(info: dict, folder: Path) -> dict:
    """`photon_fetch` for this test: the members cut into `folder` (the real one takes them out of `info`'s container)."""
    folder.mkdir(parents=True, exist_ok=True)
    out = {"base": None, "sidecar": None, "bytes": 0}
    for m in info["header"].members:
        dst = folder / m.name
        dst.write_bytes(b"B" * 4096 if m.name == "base.gguf" else b"H" * 8192)
        out["base" if m.name == "base.gguf" else "sidecar"] = dst
    return out


def test_a_photon_run_config_names_the_container_and_its_base(tmp_path, monkeypatch):
    """`--photon FILE --family inkling-2-mini`: the run config's `--native` is the container's own base.gguf, the
    `--photon` beside it is the container on the disk, and the sidecar's path is recorded (decision (i), §3.5.4)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    a, written = _install_run(tmp_path, monkeypatch)
    assert written, "the run config was written"
    cfg = written["cfg"]
    args = cfg["args"]
    assert args[0] == "--native" and args[1].endswith("base.gguf"), args
    assert "--photon" in args and args[args.index("--photon") + 1].endswith("sample.photon"), args
    assert cfg["photon_base"].endswith("base.gguf") and cfg["photon_sidecar"].endswith("hierarchy.gguf")
    assert cfg["photon_box"] == "sample.photon"
    assert cfg["photon_hierarchy"]["chunk_size"] == 512 and cfg["photon_hierarchy"]["prefix_tokens"] == 16
    assert cfg["model_name"] == "inkling-2-mini-sample"
    assert a.model == S.PHOTON_BUILD
    assert S.inkling_fit.BUILDS.get(S.PHOTON_BUILD) is None, "the run's build entry is removed again"


def test_the_photon_engine_argument_is_a_file_or_off():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S
    assert S.photon_engine_args("C:/models/inkling-2-mini/x.photon") == ["--photon", "C:/models/inkling-2-mini/x.photon"]
    assert S.photon_engine_args(None) == ["--photon", "off"]
    assert S.photon_engine_args("https://hf.co/o/r/resolve/main/x.photon") == ["--photon", "off"], "an address is not a file the engine can open"


def test_the_build_entry_carries_the_container_owns_size():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    class M:
        name = "base.gguf"
        size = 17_629_760_704

    entry = S._photon_build_entry(M())
    assert entry["file_gb"] == 17.63 and entry["file"] == "base.gguf"
    assert entry["format"] == "gguf" and entry["bodies_gb"] > 0
    with S.inkling_photon_build(entry) as name:
        assert name == S.PHOTON_BUILD and S.inkling_fit.BUILDS[S.PHOTON_BUILD] is entry
    assert S.PHOTON_BUILD not in S.inkling_fit.BUILDS