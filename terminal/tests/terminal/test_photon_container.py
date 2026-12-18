"""The `.photon` v1 header reader: the layout of `engine/include/strata/photon/photon_file.hpp`, in Python.

The tests build their own containers byte by byte (no fixture file, no network), so they fail when the Python reader
and the C++ reader ever disagree on the magic, the length, the alignment or the JSON keys.  The last group drives
`setup.py`'s routing - the model question, `--photon`, `--check` - with the network, the card and the engine
mocked, so no test downloads anything.
"""

from __future__ import annotations

import contextlib
import io
import json
import struct
import sys
import tempfile
import urllib.error
import urllib.parse
from pathlib import Path
from unittest import mock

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
    assert seen == [(info["url"], None)], "the server's own length is the pin: a container with a tail is longer than the header"
    assert h.bytes_end == h.header_bytes + 4096 + 8192 == len(raw), "here the members sit back to back, so the two agree"
    assert (out / "sample.photon").is_file(), "the container itself lands beside the members"
    assert got["base"].read_bytes() == b"B" * 4096
    assert got["sidecar"].read_bytes() == b"H" * 8192


def test_bytes_end_counts_the_padding_between_the_members():
    """The 832 bytes of Kiyo1130/Inkling2-mini-unlock-PHOTON: `bytes_total` leaves them out, `bytes_end` does not.

    Measured on the published container on 2026-12-16 (docs §2.6): `base.gguf` ends at 17,629,760,704 and
    `hierarchy.gguf` starts at 17,629,761,536, and the writer aligned the sidecar.  A download was asked for
    `header_bytes + bytes_total` and stopped 832 bytes short of the file it had just downloaded."""
    entries = [{"name": "base.gguf", "offset": 0, "size": 4096},
               {"name": "hierarchy.gguf", "offset": 4096 + 832, "size": 8192}]
    h = pc.parse_header(written({**published_header(), "entries": entries}, b"B" * 4096 + b"P" * 832 + b"H" * 8192))
    assert h.bytes_total == 4096 + 8192, "the members' own bytes, the 832-byte gap between them left out"
    assert h.bytes_end == h.header_bytes + 4096 + 832 + 8192
    assert h.bytes_end - h.header_bytes == h.bytes_total + 832


def test_a_container_with_bytes_past_its_last_member_is_not_refused(tmp_path):
    """The writer's tail: past the last declared byte the engine never looks (`photon_file.hpp` 95-107).

    `photon_fetch` asks the download for `bytes_end` and says which bytes are extra, but a member that is not whole
    in the container is still refused by the reader - the check is narrower than "any size", not weaker."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S
    entries = [{"name": "base.gguf", "offset": 0, "size": 4096},
               {"name": "hierarchy.gguf", "offset": 4096 + 832, "size": 8192}]
    header = {**published_header(), "entries": entries}
    raw = written(header, b"B" * 4096 + b"P" * 832 + b"H" * 8192 + b"z" * 4096)
    h = pc.parse_header(raw)
    info = {"url": "https://hf.co/owner/repo/resolve/main/tail.photon", "header": h}
    out = tmp_path / "out"
    seen: list = []

    def fake_download(url, dst, what=None, expect=None):
        seen.append((url, expect))
        Path(dst).write_bytes(raw)

    said: list = []
    with mock.patch.object(S, "warn", lambda msg: said.append(msg)):
        got = S.photon_fetch(None, out, info, download=fake_download)

    assert seen == [(info["url"], None)], "the download is asked for the file as the server has it, not for the header's number"
    assert h.bytes_end == len(raw) - 4096, "the 4096 bytes after it are the writer's, past every member"
    assert any("4,096 more" in line and "past the last member" in line for line in said), said
    assert got["base"].read_bytes() == b"B" * 4096
    assert got["sidecar"].read_bytes() == b"H" * 8192, "the member is cut at its own offset and size, the tail untouched"


def test_a_container_that_stops_before_its_last_member_is_refused(tmp_path):
    """A cut-off download: fewer bytes than the member table ends at is the case the check still stops on."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S
    entries = [{"name": "base.gguf", "offset": 0, "size": 4096},
               {"name": "hierarchy.gguf", "offset": 4096 + 832, "size": 8192}]
    header = {**published_header(), "entries": entries}
    raw = written(header, b"B" * 4096 + b"P" * 832 + b"H" * 8192)
    h = pc.parse_header(raw)
    info = {"url": "https://hf.co/owner/repo/resolve/main/short.photon", "header": h}
    whole: list = []

    def fake_download(url, dst, what=None, expect=None):
        whole.append(expect)
        Path(dst).write_bytes(raw[:-832])                       # it ends inside the gap before the sidecar

    with pytest.raises(SystemExit):
        S.photon_fetch(None, tmp_path / "out", info, download=fake_download)
    assert whole == [(None)], "nothing on the server was assumed to be the length: the file itself was asked for"


def test_the_alignment_matches_the_cpp_reader():
    assert pc.photon_align(0) == 0 and pc.photon_align(1) == 4096
    assert pc.photon_align(4096) == 4096 and pc.photon_align(4097) == 8192
    assert pc.ALIGNMENT == 4096 and pc.HEADER_LIMIT == 128 * 1024
    assert pc.MAGIC == MAGIC


def _install_run(tmp_path, monkeypatch, *, asked_vision="no", engine=None):
    """Drive `install_inkling2` the way `--model FILE` of a PHOTON container does, with every step that needs a
    PC, an engine or the network stubbed: returns (the run's args object, {"cfg": the config it wrote}).

    `asked_vision` is what the run was asked for (`--vision yes|no|gpu|cpu`): the default run is a `--vision no`, and
    `"yes"` is the route where a picture reader has to be fetched into the model folder.  `engine` is the program the
    install builds and keeps as a PHOTON package (owner, 2026-12-16, item 2); `None` (the default) is a PC with no
    `engine/` to build from, which is the route that warns and uses the released engine."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    entries = [{"name": "base.gguf", "offset": 0, "size": 4096},
               {"name": "hierarchy.gguf", "offset": 4096, "size": 8192}]
    box = tmp_path / "sample.photon"
    box.write_bytes(container({**published_header(), "entries": entries}, [("base.gguf", 4096), ("hierarchy.gguf", 8192)]))
    h = pc.parse_header(box.read_bytes())
    info = {"url": str(box), "source": str(box), "header": h, "family": "inkling-2-mini",
            "members": {m.name: m for m in (h.base, h.sidecar) if m is not None}}

    class A:
        photon = str(box)
        model = S.PHOTON_BUILD
        family = "inkling-2-mini"
        yes = no_start = check = inspect = False
        build = False                                      # --build: the source tree here compiles the engine
        context = None
        vision = asked_vision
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
    asked: list = []                                  # every question the run asked, in order
    monkeypatch.setenv("STRATA_LAUNCH_CHECK", "0")    # the end-of-install check asks a real program: this test has none
    built: list = []
    if engine is not None:
        def stub_photon_package(aa, shape, gpu, hip, cuda_tk, _engine=engine):
            """`photon_engine_package` without a compiler: the package the source build would have left behind."""
            built.append((shape, _engine))
            return Path(_engine)
        monkeypatch.setattr(S, "photon_engine_package", stub_photon_package)
    else:
        monkeypatch.setattr(S, "build_shape_engine", lambda *args, **kw: None)

    def answer(question, choices, default, yes, shown=None, free=None):
        """A PHOTON install asks the questions of this family and nothing of its own (owner, 2026-12-15), and a test
        has to say which ones: the model question is never asked here (`a.model` is the container already), the size
        question is not either (the container says what the model is), and the family's own questions are answered
        with their default."""
        asked.append(question)
        return default

    a = A()
    def stub_photon_fetch(aa, folder, i=None, **kw):
        """`photon_fetch` with the container already on the disk: the members are cut into `folder`, and - as the real
        one does - the container's own path is recorded (`_PHOTON["file"]`), which is what the run config's `"photon"`
        switch is decided from."""
        out = _plain_fetch(i, Path(folder))
        S._PHOTON["file"] = str(box)
        return out

    monkeypatch.setattr(S, "photon_fetch", stub_photon_fetch)
    monkeypatch.setattr(S, "engine_step", lambda *args, **kw: (None, tmp_path / "engine", {"component": "missing"}, [], {"index": 0}, None))
    def stub_fetch(aa, name, folder, own):
        """`inkling_fetch` with the network mocked: the file appears in the model folder, the size it has on the
        server would.  The real `inkling_family` decides the name and the pin (`inkling_have`, `inkling_verify`)."""
        dst = Path(folder) / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"\x00" * 4096)
        return dst

    monkeypatch.setattr(S, "inkling_fetch", stub_fetch)
    monkeypatch.setattr(S, "inkling_fetch_dflash2", lambda aa, folder, own: None)
    def stub_tokenizer(*args, **kw):
        """The tokenizer folder as the real one leaves it behind: made, and empty (no engine here to export one)."""
        out = Path(args[3])
        out.mkdir(parents=True, exist_ok=True)
        return out

    monkeypatch.setattr(S, "inkling_tokenizer_dir", stub_tokenizer)
    monkeypatch.setattr(S, "pip_install", lambda *args, **kw: None)
    monkeypatch.setattr(S, "data_folder_for", lambda aa: (tmp_path, []))
    monkeypatch.setattr(S, "runtime_packages", lambda: [])
    monkeypatch.setattr(S, "free_gb", lambda p: 400.0)
    monkeypatch.setattr(S, "home", lambda: tmp_path)
    def record(cfg_path, port, *args, **kw):
        """`--no-start`: the run stops after the config and the start script.  `install_inkling2` returns before the
        start, so the config is read here, off the disk, and the real `start()` is never reached."""
        written.update(cfg=json.loads(Path(cfg_path).read_text(encoding="utf-8-sig")), path=Path(cfg_path))
        return 0

    monkeypatch.setattr(S, "start", record)
    monkeypatch.setattr(S, "gpu_name", lambda g: "a card")
    monkeypatch.setattr(S, "effective_vram_gb", lambda g: 24.0)
    monkeypatch.setattr(S, "inkling_pc", lambda gpu, ram: (24.0, 64.0, False, False, "sm_86"))
    monkeypatch.setattr(S, "inkling_plan_extra", lambda gpu: {})
    monkeypatch.setattr(S, "inkling_plan_kv", lambda aa, backend: {})
    monkeypatch.setattr(S, "engine_exe", lambda eng: "strata-inkling.exe")
    monkeypatch.setattr(S, "_multi_gpu_cards", lambda *args, **kw: [])
    monkeypatch.setattr(S, "inkling_picture_reader", lambda *args, **kw: None)
    monkeypatch.setattr(S, "inkling_expert_flags", lambda *args, **kw: [])
    monkeypatch.setattr(S, "ask", answer)

    S._PHOTON.clear()
    S._PHOTON.update(info)
    S._PHOTON["tag"] = "inkling-2-mini-photon-sample"
    S._PHOTON["box"] = box.name
    S._PHOTON["folder"] = tmp_path / "models" / "inkling-2-mini"
    assert S.install_inkling2(a, "inkling-2-mini", {"index": 0, "name": "a card", "vram_gb": 24.0},
                              False, None, 13, [], 8099, 64.0, None) == 0
    a._asked = asked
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
    """`--model FILE` of a PHOTON container: the run config's `--native` is the container's own base.gguf, the
    container and the sidecar are recorded beside it, and the switch is a setting of the config and not an argument
    (owner, 2026-12-16, item 1) - decision (i), §3.5.4."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    a, written = _install_run(tmp_path, monkeypatch)
    assert written, "the run config was written"
    cfg = written["cfg"]
    assert a._asked == ["Context?"], a._asked       # the family's own question, answered with its default
    args = cfg["args"]
    assert args[0] == "--native" and args[1].endswith("base.gguf"), args
    assert "--photon" not in args, "--photon is the config's setting, never an argument a person writes"
    assert cfg["photon"] == "auto", "a container on the disk: the engine decides from it"
    # owner, 2026-12-18: the two-session path is written by the install, so a fresh clone needs no hand edit
    assert cfg["env"]["STRATA_PHOTON_HIERARCHY"] == "1", cfg.get("env")
    assert "STRATA_DEBUG" not in cfg["env"], "the diagnosis switch is never part of an install"
    assert cfg["photon_base"].endswith("base.gguf") and cfg["photon_sidecar"].endswith("hierarchy.gguf")
    assert cfg["photon_box"] == "sample.photon"
    assert cfg["photon_hierarchy"]["chunk_size"] == 512 and cfg["photon_hierarchy"]["prefix_tokens"] == 16
    assert cfg["model_name"] == "inkling-2-mini-sample"
    assert a.model == S.PHOTON_BUILD
    assert S.inkling_fit.BUILDS.get(S.PHOTON_BUILD) is None, "the run's build entry is removed again"


@pytest.mark.parametrize("asked, pictures", [("no", False), ("yes", True)])
def test_a_photon_install_reaches_the_end_with_and_without_a_picture_reader(tmp_path, monkeypatch, asked, pictures):
    """The owner's item 2: the same failure must not be met twice.

    `--vision yes` used to die at step 5 on `inkling_family.files_of(PHOTON_BUILD, ...)`, which reads the pinned
    build table and has no entry for a container - the model file is the container's own base.gguf and the only
    extra file a container does not hold is the picture reader, fetched as for every build.

    Everything from the extraction to the end runs for real: `inkling_family` and `inkling_fit` (the placement, the
    context rule, the flags), `write_setup_config` and `write_run_script`.  The network, the engine, the card and the
    questions are the mocks of `_install_run`, so nothing is downloaded and no test depends on a build table the
    container is not in."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    a, written = _install_run(tmp_path, monkeypatch, asked_vision=asked)
    assert written, "the run stopped before the config was written"
    cfg = written["cfg"]
    args = cfg["args"]

    assert args[0] == "--native" and args[1].endswith("base.gguf"), args
    assert "--photon" not in args and cfg["photon"] == "auto", "the switch is the config's own setting (item 1)"
    assert cfg["photon_sidecar"].endswith("hierarchy.gguf")
    assert args[args.index("--draft"): args.index("--draft") + 2] == ["--draft", "off"], "no DFlash 2 file: no drafter"

    folder = tmp_path / "models" / "inkling-2-mini"
    vision_file = folder / S.inkling_family.VISION_FILE
    if pictures:
        assert vision_file.is_file(), "the picture reader was fetched into the model folder"
        assert "--vision" in args and args[args.index("--vision") + 1] == str(vision_file), args
    else:
        assert "--vision" not in args, args
        assert not vision_file.exists(), "text only: no picture reader is downloaded"

    # the config on the disk is what the run wrote, and every path it names is a real file
    on_disk = json.loads(Path(written["path"]).read_text(encoding="utf-8-sig"))
    assert on_disk["args"] == args and on_disk["exe"] == cfg["exe"] and on_disk["port"] == 8099
    assert Path(on_disk["cwd"]).is_dir() and Path(on_disk["tokenizer"]).is_dir()   # and the run's own folder
    assert Path(on_disk["photon_base"]).is_file() and Path(on_disk["photon_sidecar"]).is_file()
    assert Path(on_disk["photon_container"]).name == "sample.photon"
    assert (tmp_path / "run-inkling-2-mini-photon-sample.bat").is_file(), "the start script was written"
    assert "--config" in (tmp_path / "run-inkling-2-mini-photon-sample.bat").read_text(encoding="utf-8"), "it starts this config"

    # the planner ran against the entry derived from the container's own file, and it is gone again afterwards
    assert a.model == S.PHOTON_BUILD
    assert S.inkling_fit.BUILDS.get(S.PHOTON_BUILD) is None, "the run's build entry is removed again"
    assert cfg["parallel"] >= 1 and cfg["drafting"] in ("off", "auto", "dflash2")


def test_the_photon_switch_of_a_run_config_is_a_file_or_off(tmp_path):
    """Item 1: the switch a run config carries (`cfg["photon"]`) and the container it points at.
    `photon_switch_pair` is the pair `install_inkling2` writes - the key's name and its value, never an argument
    (owner, 2026-12-16)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    box = tmp_path / "x.photon"
    box.write_bytes(MAGIC)
    assert list(S.photon_switch_pair(box)) == ["photon", "auto"]
    assert list(S.photon_switch_pair(None)) == ["photon", "off"], "no container on the disk: the model runs plain"
    assert list(S.photon_switch_pair(Path("https://hf.co/o/r/resolve/main/x.photon"))) == ["photon", "off"], "an address is not a file"
    assert list(S.photon_switch_pair(tmp_path / "other.gguf")) == ["photon", "off"], "not a container"


def test_the_launch_script_names_the_server_and_the_config(tmp_path):
    """Item 4's script: `write_run_script` writes `launch_command`, the command an install checks, so the script and
    the check cannot name different commands."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    cfg_path = tmp_path / "strata-sample.json"
    cfg_path.write_text(json.dumps({"exe": "strata-inkling.exe", "args": ["--native", "base.gguf"]}), encoding="utf-8")
    cmd = S.launch_command(cfg_path, 8099, True)
    assert cmd[1].endswith("server.py") and "--config" in cmd and str(cfg_path) in cmd and "--port" in cmd
    assert cmd[-1] == "--open" and "--open" not in S.launch_command(cfg_path, 8099, False)
    home = tmp_path / "home"
    home.mkdir()
    with mock.patch.object(S, "home", lambda: home):
        script = S.write_run_script("Sample", cfg_path, 8099, True)
    text = script.read_bytes().decode("utf-8") if S.WIN else script.read_text(encoding="utf-8")
    assert "server.py" in text and str(cfg_path) in text and "--open" in text


def test_a_build_folder_of_a_shape_names_its_program(tmp_path):
    """Item 2's placement: `local_engine.entrypoint_name` finds the program a build folder holds (`strata-inkling`),
    and a folder without one has none - which is what `add_build` refuses."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT / "terminal"))
    from strata_control import local_engine

    build = tmp_path / "build"
    build.mkdir()
    (build / ("strata-inkling" + (".exe" if local_engine.os.name == "nt" else ""))).write_bytes(b"MZ")
    assert local_engine.entrypoint_name(build) == "strata-inkling"
    empty = build / "empty"
    empty.mkdir()
    assert local_engine.entrypoint_name(empty) is None
    assert local_engine._ENTRYPOINTS[0] == "strata", "a folder with both keeps the Strata engine"


def test_the_photon_install_route_is_a_list_of_families():
    """Owner, 2026-12-15: no model name in the PHOTON code.  Which families a container may be installed for is one
    list in `setup.py` (`PHOTON_ROUTE_FAMILIES`) and a new engine joins it there; the reader's own mapping of
    architectures to families is wider than the route list, and both cases are named by `main()` - an architecture the
    reader does not know, and a family it knows without a route."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S
    assert S.PHOTON_ROUTE_FAMILIES, "at least one family has a PHOTON install route"
    assert S.PHOTON_ROUTE_FAMILIES <= set(S.INKLING_FAMILIES), S.PHOTON_ROUTE_FAMILIES
    assert set(S.photon_container.ARCH_TO_FAMILY.values()) >= S.PHOTON_ROUTE_FAMILIES, \
        "every family of the route list is one the reader names a family for"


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


URL = "https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON/resolve/main/Inkling2-mini-unlock-PHOTON.photon"

#: The real repository, as the tree API answers it: one container, a sums file, a README and the gitattributes.
_REPO = "Kiyo1130/Inkling2-mini-unlock-PHOTON"
_TREE = [
    {"type": "file", "path": "Inkling2-mini-unlock-PHOTON.photon", "size": 17643048960,
     "lfs": {"oid": "5" * 64, "size": 17643048960}},
    {"type": "file", "path": "SHA256SUMS", "size": 101},
    {"type": "file", "path": "README.md", "size": 2048},
    {"type": "file", "path": ".gitattributes", "size": 512},
]
_SUMS = ("5" * 64 + "  Inkling2-mini-unlock-PHOTON.photon\n").encode("utf-8")


class _Listing(io.BytesIO):
    """A body with the one thing `urlopen`'s answer has and `io.BytesIO` does not: `info()`, for `read_header()`'s
    `Content-Length` of a `blob/` address (setup.py 1119-1121)."""

    def info(self):
        return {"Content-Length": "0"}


def _net(entries=_TREE, sums=_SUMS, status=200):
    """`setup.netpolicy.urlopen` as a fake: the tree API and the `resolve/` addresses of `entries` / `sums`.

    The shape `tools/test_setup_model_pins.py` patches with: `netpolicy.urlopen(req, timeout=...)` returns a
    file-like object and `setup._open_net` is the only thing that opens.  A `resolve/` address of a `.photon` is
    answered by the published container, so a `photon_read()` on it goes on to the header as it does on the net."""
    def urlopen(req, timeout=None):
        url = req.full_url
        if "/api/models/" in url:
            if status != 200:
                raise urllib.error.HTTPError(url, status, "x", {}, None)
            # the real tree API: `tree/<rev>/<a FILE>` is a 404 (only a folder is listed), so a test cannot pass by
            # asking for a file the way the first version of `photon_format()` did (the owner's blob/ run, 2026-12-17)
            tail = url.split("/tree/", 1)[1].split("/", 1)[1] if url.count("/tree/") and "/" in url.split("/tree/", 1)[1] else ""
            tail = urllib.parse.unquote(tail).strip("/")
            if tail and any(e.get("type") == "file" and e.get("path") == tail for e in entries):
                raise urllib.error.HTTPError(url, 404, "Entry not found", {}, None)
            return _Listing(json.dumps(entries).encode("utf-8"))
        if url.endswith("/" + "SHA256SUMS"):
            return _Listing(sums if sums is not None else b"")
        return _Listing(written(published_header(), b"B" * 4096 + b"H" * 8192))
    return urlopen


def _listing(monkeypatch, entries=_TREE, sums=_SUMS, status=200):
    """Patch `netpolicy.urlopen` with `_net(...)`, clear this run's file-list cache and return the seen addresses."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    seen: list = []

    def urlopen(req, timeout=None):
        seen.append(req.full_url)
        return _net(entries, sums, status)(req, timeout=timeout)

    monkeypatch.setattr(S.netpolicy, "urlopen", urlopen)
    monkeypatch.setattr(S, "_PHOTON_REF_CACHE", {})
    monkeypatch.setattr(S, "_PHOTON_YES", False)
    return seen


def _boxed_box(tmp_path, monkeypatch, name="Inkling2-mini-unlock-PHOTON.photon", header=None):
    """A `.photon` on the disk with `header` (the published one by default) - the local-branch tests' container,
    read wherever an address is read (the same stubbing `_boxed` does for the routing tests)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    box = Path(tmp_path) / name
    box.write_bytes(written(header or published_header(), b"B" * 4096 + b"H" * 8192))
    monkeypatch.setattr(pc, "read_header", _reader_for(_header_for(Path(tmp_path))))
    monkeypatch.setattr(S.photon_container, "read_header", _reader_for(_header_for(Path(tmp_path))))
    return box


def _box(tmp_path):
    """A `.photon` on the disk with the published header and the two members the tests use."""
    entries = [{"name": "base.gguf", "offset": 0, "size": 4096},
               {"name": "hierarchy.gguf", "offset": 4096, "size": 8192}]
    box = tmp_path / "sample.photon"
    box.write_bytes(written({**published_header(), "entries": entries}, b"B" * 4096 + b"H" * 8192))
    return box


def _run_main(tmp_path, monkeypatch, argv, *, answer, ask_seen=None, install_seen=None, download=None,
              ask=True, extra=None):
    """`setup.main()` over `argv` with the network, the card, the engine and the questions mocked.

    Nothing reaches the network: `read_header` answers from the bytes of `_box` (the same container for the URL and
    for a path), `download` writes them, and the signed feed is left out by name (a full run asks it for models).
    The model question is answered with `answer` - a number, "url" or a `.photon` address, `None` to read the lines
    from `builtins.input` - and every installer the routing can reach records that it was reached, so a test can say
    which route a given input took without running any of them.  `ask=False` keeps the real `ask()`, which then reads
    the answers itself."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    raw = _written(published_header())
    (tmp_path / "sample.photon").write_bytes(raw)
    monkeypatch.setattr(pc, "read_header", _reader_for(_header_for(tmp_path)))
    monkeypatch.setattr(S.photon_container, "read_header", _reader_for(_header_for(tmp_path)))
    monkeypatch.setattr(S, "download", download or
                        (lambda url, dst, what=None, expect=None, **kw:
                         (Path(dst).parent.mkdir(parents=True, exist_ok=True), Path(dst).write_bytes(raw))[1]))
    monkeypatch.setattr(S, "feed_models_setup", lambda feed=None, fetch=True: None)
    _BOXED_HEADERS.setdefault(Path(tmp_path), published_header())   # a routed test that boxed its own container keeps it
    def fake_engine(*rest, **kw):
        eng = tmp_path / "engine"
        eng.mkdir(exist_ok=True)
        (eng / "BUILD.json").write_text('{"version": "0.0.0", "archs": ["86"]}', encoding="utf-8")
        return eng

    def stub_download_now(url, dst, what=None, expect=None, **kw):
        """`download()` with the network mocked: the file appears with bytes (a `.photon` keeps its own, so the
        container's members can be cut out of what `download` wrote)."""
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw if dst.suffix == ".photon" else b"\x00" * 4096)
        return dst

    for name in ("install_qwen4", "install_own_path", "install_hy4_flash", "install_ling32_air"):
        monkeypatch.setattr(S, name,
                            lambda *a, _name=name, **kw: (install_seen.append((_name, a)), 0)[1]
                            if install_seen is not None else 0)

    def recorded(a, family, *rest, **kw):
        install_seen.append(("install_inkling2", (a, family) + rest))
        return 0

    def recorded_photon(a, family, *rest, **kw):
        """The real `inkling_photon_install`: the container is read, the run is named after it and `a.model` becomes
        PHOTON_BUILD - and then the `install_inkling2` it hands over to, which is the one recorded above."""
        src = getattr(a, "_photon_source", None) or S.photon_container_url(a.model)   # as the real route reads it
        info = S.photon_read(src)
        if info["family"] != family:
            S.fail(f"the container is of {info['family']}, not {family}")
        a.model = S.PHOTON_BUILD
        box = Path(str(src).split("?")[0]).name
        S._PHOTON.clear()
        S._PHOTON.update(info)
        S._PHOTON["tag"] = ("inkling-2-mini-photon-" + box[: -len(".photon")]).lower()
        S._PHOTON["box"] = box
        S._PHOTON["folder"] = S.inkling_folder(a)
        install_seen.append(("inkling_photon_install", (a, family) + rest))
        return S.install_inkling2(a, family, *rest, **kw)

    def recorded_inner(a, family, *rest, **kw):
        """The `install_inkling2` the PHOTON route calls: recorded, and the real function runs when the run asked for
        it for real (`_run_main(..., extra={"install_inkling2": ...})` replaces this one)."""
        install_seen.append(("install_inkling2", (a, family) + rest))
        return 0

    for name, fn in (("install_inkling2", recorded_inner), ("inkling_photon_install", recorded_photon)):
        monkeypatch.setattr(S, name, fn)

    for name in ("check_shards",):                   # the stubs write plain files: the shard check, the size reads,
        monkeypatch.setattr(S, name, lambda *rest, **kw: None)     # the pack's own tool and the engine build are a
    monkeypatch.setattr(S, "verify_sha256", lambda s, *rest, own=False: None)   # test of a route, not of a download,
    monkeypatch.setattr(S, "model_files_gb", lambda model: 0.0)   # and no test here compiles anything
    monkeypatch.setattr(S, "install_build_tools", lambda *rest, **kw: None)
    monkeypatch.setattr(S, "build_engine", fake_engine)
    monkeypatch.setattr(S, "build_engine_hip", fake_engine)
    monkeypatch.setattr(S, "get_prebuilt", lambda *rest, **kw: None)
    monkeypatch.setattr(S, "get_prebuilt_hip", lambda *rest, **kw: None)
    monkeypatch.setattr(S, "run", lambda cmd, **kw: None)
    monkeypatch.setattr(S, "prepared_again", lambda *rest, **kw: True)
    monkeypatch.setattr(S, "prepared_files", mock.Mock(stamp=lambda *rest, **kw: None))
    monkeypatch.setattr(S, "download", stub_download_now)
    monkeypatch.setattr(S, "mark_whole_unless_pinned", lambda *rest, **kw: None)   # the stub's files are not GGUF
    import gguf_reader as _gr

    class _NoGguf:
        """A model file the stub wrote: parses as nothing, so nothing is read out of it."""

        def __init__(self, path):
            self.tensors = []
            self.metadata = {}
            self.data_start = 0

    monkeypatch.setattr(_gr, "GGUFFile", _NoGguf)

    state = {"n": 0}

    def fake_ask(question, choices, default, yes, shown=None, free=None):
        """The real `ask()`'s rules, so a test says which answer the screen itself would accept: a listed choice,
        the "url" marker, an "url:" address (a Hugging Face page, and with it any `.photon` download address) and
        whatever `free(text)` says is this question's own answer.  `answer` may be one answer or a list of them,
        one question after another."""
        state["n"] += 1
        if ask_seen is not None:
            ask_seen.append(question)
        typed = (answer if not isinstance(answer, (list, tuple))
                 else answer[min(state["n"], len(answer)) - 1])
        if typed is None:                            # nothing to answer with (the real ask() reads it instead)
            return default
        typed = str(typed).strip()
        if any(c.lower() == typed.lower() for c in choices):
            return next(c for c in choices if c.lower() == typed.lower())
        if typed.lower() in ("url", "u", "h", "http", "https"):
            return "url"
        if typed.lower().startswith(("http://", "https://", "hf:")):
            return "url:" + typed
        if free is not None and free(typed):
            return typed
        return default

    if ask:
        monkeypatch.setattr(S, "ask", fake_ask)
    card = {"index": 0, "name": "a card", "vram_gb": 24.0, "arch": "86", "driver": "581.42", "count": 1}
    monkeypatch.setattr(S, "gpus", lambda: [dict(card)])
    monkeypatch.setattr(S, "amd_gpus", lambda: [])
    monkeypatch.setattr(S, "gpu_info", lambda i: dict(card))
    monkeypatch.setattr(S, "ram_gb", lambda: 64.0)
    monkeypatch.setattr(S, "cpu_info", lambda: (8, True, False))
    monkeypatch.setattr(S, "installed_configs", lambda: [])
    monkeypatch.setattr(S, "data_folder_for", lambda aa: (tmp_path, []))
    monkeypatch.setattr(S, "data_folder_in_place", lambda: (tmp_path, []))
    monkeypatch.setattr(S, "load_settings", lambda: {})
    monkeypatch.setattr(S, "free_gb", lambda p: 400.0)
    monkeypatch.setattr(S, "home", lambda: tmp_path)
    monkeypatch.setattr(S, "inkling_offered", lambda a=None: True)
    monkeypatch.setattr(S, "inkling_folder", lambda a: tmp_path / "models" / "inkling-2-mini")
    monkeypatch.setattr(S, "engine_update_note", lambda: None)
    for name, fn in (extra or {}).items():            # a test's own stub, last so it wins
        monkeypatch.setattr(S, name, fn)
    out = io.StringIO()
    # a repository is answered with the container this test boxed, so a `--model <a repository page>` run reads it as
    # one PHOTON file; a path and a `resolve/` address need no listing at all (`photon_format()`'s local branch)
    def _fake_net(req, timeout=None):
        # only the PHOTON repository holds a container; any other repository (the Qwen4 one a test types) holds GGUF
        # shards, as the real file list says - the earlier fake answered every repository with a `.photon`, which only
        # passed while the model question never read a typed address (the owner's --update run, 2026-12-17)
        url = req.full_url
        if "/api/models/" in url and "/" + _REPO + "/" not in url:
            return _Listing(json.dumps([{"type": "file", "path": "model-00001-of-00002.gguf", "size": 4096,
                                         "lfs": {"oid": "6" * 64, "size": 4096}}]).encode("utf-8"))
        if "/api/models/" not in url:
            return _Listing(b"")                       # a SHA256SUMS or a header read: nothing to say here
        return _Listing(json.dumps([{"type": "file", "path": "Inkling2-mini-unlock-PHOTON.photon",
                                     "size": len(raw),
                                     "lfs": {"oid": "5" * 64, "size": len(raw)}}]).encode("utf-8"))

    with contextlib.redirect_stdout(out), mock.patch.object(sys, "argv", list(argv)), \
            mock.patch.object(S.netpolicy, "urlopen", _fake_net):
        code = S.main()
    return code, out.getvalue()


#: the header of the container a routing test wrote with `_boxed`, so `read_header` answers with it (a test that
#: wrote none reads the published header, as before).
_BOXED_HEADERS: dict = {}


def _header_for(tmp_path) -> dict:
    """The header the mocked reader answers with: the last one `_boxed` wrote in `tmp_path`, the published one when
    the test wrote no container of its own."""
    return _BOXED_HEADERS.get(Path(tmp_path), published_header())


def _reader_for(header: dict):
    """A `read_header` that answers with `header` for any address: the routing tests read the container their own
    test wrote, and only its header decides the route.  An address the disk does not have is answered with a parsed
    header of that one, so `photon_read` - which reads the members as well - gets the same container."""
    def read(url, **kw):
        raw = Path(str(url)).read_bytes() if Path(str(url)).is_file() else b""
        return pc.parse_header(raw if raw else _written(header), path=str(url))
    return read


class _Fixed:
    """A header whose only job is the architecture and the family it names."""

    def __init__(self, info: dict):
        self._info = info

    @property
    def architecture(self) -> str:
        return str((self._info.get("runtime", {}).get("source", {}) or {}).get("architecture") or "")

    @property
    def family(self) -> str | None:
        return pc.family_of(self.architecture)


def _written(header: dict) -> bytes:
    """The bytes of a `.photon` with this header and the two members the tests use."""
    return written({**header, "entries": [{"name": "base.gguf", "offset": 0, "size": 4096},
                                         {"name": "hierarchy.gguf", "offset": 4096, "size": 8192}]},
                   b"B" * 4096 + b"H" * 8192)


def _boxed(tmp_path, monkeypatch, name, *, header, data=True):
    """A container of the given header on the disk, and `setup.py` reading it wherever an address is read.

    `data=False` leaves other bytes under a second name, so the header reader answers for the `.photon` while
    `download` writes something else: a model folder is checked shard by shard and a `.photon` is not a GGUF."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    raw = _written(header)
    box = tmp_path / name
    box.write_bytes(raw)
    _BOXED_HEADERS[Path(tmp_path)] = header
    monkeypatch.setattr(pc, "read_header", lambda url, **kw: pc.parse_header(raw))
    monkeypatch.setattr(S.photon_container, "read_header", lambda url, **kw: pc.parse_header(raw))
    if not data:
        other = tmp_path / (name + ".data")
        other.write_bytes(b"\x00" * 4096)
        monkeypatch.setattr(S, "download",
                            lambda url, dst, what=None, expect=None, **kw:
                            (Path(dst).parent.mkdir(parents=True, exist_ok=True),
                             Path(dst).write_bytes(other.read_bytes()))[1])
    return box


def test_a_photon_address_typed_at_the_model_question_installs_the_container(tmp_path, monkeypatch):
    """The owner's item 1, the model screen: a container address typed at "Which model?" is read, its family comes
    from its own header, and the run goes to the PHOTON installer - and from there to the ordinary Inkling-2-Mini
    installer with the container as the model (`a.model == PHOTON_BUILD`).  The members themselves are cut by
    `photon_fetch` and the run config that comes out of the last step is what
    `test_a_photon_run_config_names_the_container_and_its_base` checks: `--native` the container's own base.gguf,
    `--photon` the container beside it."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S
    install_seen: list = []
    asked: list = []
    handed: list = []

    def stub_install(a, family, gpu, hip, amd, cuda_tk, multi, port, ram, adopted):
        """The `install_inkling2` of a PHOTON route (`inkling_photon_install` hands it over with the container as the
        model, and those ten arguments)."""
        handed.append((a.model, family))
        install_seen.append(("install_inkling2", (a, family)))
        return 0

    _boxed(tmp_path, monkeypatch, Path(URL.split("?")[0]).name, header=published_header(), data=False)
    code, out = _run_main(tmp_path, monkeypatch, ["setup.py"], answer=URL, ask_seen=asked,
                          install_seen=install_seen, extra={"install_inkling2": stub_install})
    assert code == 0, out
    assert [name for name, _ in install_seen] == ["inkling_photon_install", "install_inkling2"], install_seen
    assert handed == [(S.PHOTON_BUILD, "inkling-2-mini")], handed   # the container is the model, its own family
    assert S._PHOTON["box"].endswith(".photon"), S._PHOTON   # and the run is named after the container itself
    assert "PHOTON container: inkling2_loop -> inkling-2-mini" in out, out[-3000:]   # read from the container
    assert "Which model?" in asked, asked
    assert ".photon" in out, "the model screen says the `.photon` answer is read"


def test_the_model_question_still_routes_a_number_and_a_repository_url(tmp_path, monkeypatch):
    """The same screen, the answers it had before, read by the real `ask()` from typed lines: a number is the family
    the list names, a repository URL the Qwen4-35B-A3B one, and neither is the PHOTON route - which is what the new
    `.photon` line on the menu must not change.  The number is looked up in the screen's own list rather than
    hard-coded, because that is what the person reads."""
    from setup import (FAMILIES, HY4_FAMILIES, INKLING_FAMILIES, LING32_FAMILIES, OWN_PATH_FAMILIES,
                       QWEN4_FAMILIES, menu_families)

    fams = [f for f in menu_families(False) if not FAMILIES[f].get("feed")]   # the list has no feed model here (none on this PC)
    rest = [*(f for f in OWN_PATH_FAMILIES if not OWN_PATH_FAMILIES[f].get("feed")),
            *(f for f in OWN_PATH_FAMILIES if OWN_PATH_FAMILIES[f].get("feed")),
            *(f for f in HY4_FAMILIES), *(f for f in INKLING_FAMILIES),
            *(f for f in LING32_FAMILIES), *(f for f in QWEN4_FAMILIES)]
    inkling_number = str(len(fams) + rest.index(next(iter(INKLING_FAMILIES))) + 1)

    for typed_lines, name in (((inkling_number,), "install_inkling2"),
                              ("url:https://hf.co/o/r", "install_qwen4"),
                              (("url", "https://hf.co/o/r"), "install_qwen4")):
        lines = iter(tuple(typed_lines))

        def typed(prompt="", _lines=lines):
            try:
                return next(_lines)
            except StopIteration:
                return ""

        install_seen: list = []
        with mock.patch("builtins.input", typed):
            try:
                _run_main(tmp_path, monkeypatch, ["setup.py"], answer=None, install_seen=install_seen, ask=False)
            except SystemExit:
                pass
        assert install_seen, (typed_lines, "no installer was reached")
        reached = install_seen[0][0]
        assert reached == name, (typed_lines, reached)
        assert reached != "inkling_photon_install", (typed_lines, reached)
        _BOXED_HEADERS.pop(Path(tmp_path), None)      # the next answer must not read this one's header


def test_a_photon_at_the_model_question_of_a_run_that_is_not_asked_still_goes_to_the_container(tmp_path, monkeypatch):
    """`--model <a .photon>` without `--family`: the family is the container's own and the run reaches the PHOTON
    route - the same one the command line takes (the family is read from the header, never from the address)."""
    install_seen: list = []
    code, out = _run_main(tmp_path, monkeypatch, ["setup.py", "--model", URL], answer="1", install_seen=install_seen)
    assert code == 0, out
    assert [name for name, _ in install_seen] == ["inkling_photon_install", "install_inkling2"], install_seen


def test_a_photon_check_reads_the_header_and_stops(tmp_path, monkeypatch):
    """`--model FILE --check` of a PHOTON container is the plan: the members are named, nothing is installed, nothing
    is downloaded (owner, 2026-12-17: --model is the one door; --photon is retired)."""
    install_seen: list = []
    box = _box(tmp_path)
    code, out = _run_main(tmp_path, monkeypatch, ["setup.py", "--model", str(box), "--check"],
                          answer="1", install_seen=install_seen)
    assert code == 0, out
    assert install_seen == [], "a plan installs nothing"
    assert "nothing was downloaded" in out and "hierarchy.gguf" in out, out


def test_the_retired_photon_option_names_model_and_stops(tmp_path, monkeypatch):
    """`--photon` is retired (owner, 2026-12-17): it is never taken as `--model` silently - one line names the
    `--model` that does it, with the very value typed, the run stops with exit 2, and nothing is read or installed."""
    install_seen: list = []
    box = _box(tmp_path)
    with pytest.raises(SystemExit) as raised:
        _run_main(tmp_path, monkeypatch, ["setup.py", "--photon", str(box), "--check"],
                  answer="1", install_seen=install_seen)
    assert raised.value.code == 2
    assert install_seen == [], install_seen


def test_the_retired_photon_option_is_not_in_the_help():
    """The help names --model for a PHOTON model and says nothing of --photon."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S
    src = Path(S.__file__).read_text(encoding="utf-8")
    at = src.index('ap.add_argument("--photon"')
    assert "help=argparse.SUPPRESS" in src[at:at + 200]


def _other_family_header() -> dict:
    published = published_header()
    return {**published, "runtime": {**published["runtime"],
                                     "source": {**published["runtime"]["source"], "architecture": "qwen4exp"}}}


def test_a_container_of_another_family_is_named_at_the_model_question(tmp_path, monkeypatch):
    """A `.photon` whose `runtime.source.architecture` is not Inkling-2-Mini: one plain sentence that names the
    architecture, and no installer reached."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    box = _boxed(tmp_path, monkeypatch, "q4.photon", header=_other_family_header())
    install_seen: list = []
    with pytest.raises(SystemExit) as raised:
        _run_main(tmp_path, monkeypatch, ["setup.py"], answer=str(box), install_seen=install_seen)
    assert raised.value.code == 1
    assert install_seen == [], install_seen


def test_a_container_of_another_family_at_model_is_named_too(tmp_path, monkeypatch):
    """The same container at `--model` (no `--family`): the family still comes from the header, so the run stops with
    the same sentence instead of installing it as another family's model."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    box = _boxed(tmp_path, monkeypatch, "q4b.photon", header=_other_family_header())
    install_seen: list = []
    with pytest.raises(SystemExit) as raised:
        code, out = _run_main(tmp_path, monkeypatch, ["setup.py", "--model", str(box)], answer="1", install_seen=install_seen)
        assert code == 0, out                      # it does not stop before the question: the run reaches the routing
    assert raised.value.code == 1
    assert install_seen == [], install_seen


# ---- stages A-D: a `--model` that is a Hugging Face repository (no network: `_net` is faked) ----

def test_a_repository_page_is_read_as_one_container(monkeypatch):
    """Stage A + C: the repository page of the real model - one `.photon`, a `SHA256SUMS`, a README and a
    `.gitattributes` - is one PHOTON container at its own `resolve/` address, of the size and the SHA-256 the
    repository declares, with the sums line that names it."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    seen = _listing(monkeypatch)
    fmt = S.photon_format(S.model_ref("https://huggingface.co/" + _REPO))
    assert fmt is not None
    assert fmt.urls == (f"https://huggingface.co/{_REPO}/resolve/main/Inkling2-mini-unlock-PHOTON.photon",), fmt.urls
    assert fmt.size == 17643048960 and fmt.sha256 == "5" * 64
    assert (fmt.sums[0][1], fmt.sums[0][0]) == ("Inkling2-mini-unlock-PHOTON.photon", "5" * 64), fmt.sums
    assert any(u.endswith("/api/models/" + _REPO + "/tree/main") for u in seen), seen


def test_a_tree_blob_resolve_address_and_hf_all_name_the_same_container(monkeypatch):
    """Stage A: a `tree/`, a `blob/` and a `resolve/` address (a `?download=true` one included), `hf:<o>/<r>` and
    `ms:<o>/<r>` all name the repository and the container it holds: `model_ref()` keeps what the address says (a
    `tree/` page is the repository, a `blob/` / `resolve/` address the file inside it) and `photon_format()` reads
    them to the same `PhotonFormat`, one `resolve/` address and nothing else.  A `#<path>` keeps the path."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    _listing(monkeypatch)
    page = "https://huggingface.co/" + _REPO
    file = "Inkling2-mini-unlock-PHOTON.photon"
    same = [(r.endpoint, r.repo, r.revision, r.path)
            for r in (S.model_ref(page + "/blob/main/" + file), S.model_ref(page + "/resolve/main/" + file),
                      S.model_ref(page + "/resolve/main/" + file + "?download=true"))]
    assert same == [("https://huggingface.co", _REPO, "main", file)] * 3, same
    assert S.model_ref("hf:" + _REPO).repo == _REPO and S.model_ref("ms:" + _REPO).repo == _REPO
    assert S.model_ref(page + "/tree/main").path is None               # a `tree/` page is the repository itself
    assert S.model_ref("hf:" + _REPO + "#" + file).variant == file
    assert S.model_ref("hf:" + _REPO + "#" + file).path == file
    assert S.photon_container_url(page + "/resolve/main/" + file + "?download=true") == \
        f"https://huggingface.co/{_REPO}/resolve/main/{file}"
    fmts = [S.photon_format(S.model_ref(a)) for a in
            (page + "/blob/main/" + file, page + "/resolve/main/" + file,
             page + "/resolve/main/" + file + "?download=true", "hf:" + _REPO, "ms:" + _REPO)]
    assert all(f is not None and f.urls == (f"https://huggingface.co/{_REPO}/resolve/main/{file}",) for f in fmts), fmts
    assert all(f.ref is not None for f in fmts), fmts


def test_hf_endpoint_is_the_host_of_a_page_url_and_of_hf(monkeypatch):
    """Stage A: `HF_ENDPOINT` is the mirror rule the rest of setup follows, so a page URL typed as `hf.co/...` and
    `hf:` both take the configured endpoint - and a URL of another host keeps that host."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    _listing(monkeypatch)
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com")
    assert S.model_ref("https://huggingface.co/" + _REPO).endpoint == "https://hf-mirror.com"
    assert S.model_ref("https://hf.co/" + _REPO).endpoint == "https://hf-mirror.com"
    assert S.model_ref("hf:" + _REPO).endpoint == "https://hf-mirror.com"
    assert S.model_ref("https://example.com/" + _REPO).endpoint == "example.com"     # another host keeps its own host name
    assert S.model_ref("https://example.com/" + _REPO).path is None


def test_a_path_on_this_pc_is_a_container_of_its_own(tmp_path, monkeypatch):
    """Stage A + D: a `.photon` on the disk needs no repository and no file list: the local branch answers, and a
    `file://` URL is the same file read the same way.  Nothing is opened."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    seen = _listing(monkeypatch)
    box = _boxed_box(tmp_path, monkeypatch)
    fmt = S.photon_format(S.model_ref(str(box)))
    assert fmt is not None and fmt.urls == (str(box),) and fmt.size == box.stat().st_size
    assert seen == [], seen
    assert S.photon_container_url(str(box)) == str(box)
    assert S.photon_container_url(box.as_uri()) == box.as_uri()


def test_a_repository_without_a_container_is_the_external_one(monkeypatch):
    """Stage C: a repository with no `.photon` in it is `None` - `main()`'s cue that it is the external Qwen4
    repository it already was (no stop, no PHOTON route)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    _listing(monkeypatch, entries=[{"type": "file", "path": "shard1.gguf", "size": 11868602656, "lfs": {"oid": "a" * 64, "size": 11868602656}},
                                   {"type": "file", "path": "mmproj.gguf", "size": 902822144, "lfs": {"oid": "c" * 64, "size": 902822144}}])
    assert S.photon_format(S.model_ref("https://huggingface.co/" + _REPO)) is None


def test_a_folder_of_a_repository_reads_its_own_level(monkeypatch):
    """Stage C: a `#<folder>/<file>` and a folder address are read as one level of the repository - never
    recursive, and one of several `.photon` files is picked by the path that was named."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    _listing(monkeypatch, entries=[{"type": "directory", "path": "packs/"},
                                   {"type": "file", "path": "packs/a.photon", "size": 100, "lfs": {"oid": "a" * 64, "size": 100}},
                                   {"type": "file", "path": "packs/b.photon", "size": 200, "lfs": {"oid": "b" * 64, "size": 200}}],
             sums=None)
    fmt = S.photon_format(S.model_ref("hf:" + _REPO + "#packs/b.photon"))
    assert fmt is not None and fmt.urls == (f"https://huggingface.co/{_REPO}/resolve/main/packs/b.photon",), fmt.urls


def test_a_folder_with_several_containers_names_them_and_yes_stops(monkeypatch, capsys):
    """Stage C + the owner's rule: two `.photon` in one folder are named (name, size, sha256) and a `--yes` run is
    told and stops with exit 2 - it never picks the first one."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    _listing(monkeypatch, entries=[{"type": "directory", "path": "packs/"},
                                   {"type": "file", "path": "packs/a.photon", "size": 100, "lfs": {"oid": "a" * 64, "size": 100}},
                                   {"type": "file", "path": "packs/b.photon", "size": 200, "lfs": {"oid": "b" * 64, "size": 200}}],
             sums=None)
    ref = S.model_ref("https://huggingface.co/" + _REPO + "/tree/main/packs")
    with pytest.raises(SystemExit) as raised:
        S.photon_format(ref, yes=True)
    assert raised.value.code == 2
    out = capsys.readouterr().out
    assert "packs/a.photon" in out and "packs/b.photon" in out and "2 PHOTON containers" in out


def test_a_folder_without_a_container_stops(monkeypatch, capsys):
    """Stage C: a folder that holds no `.photon` at all is named and stopped - a folder was asked for, and it is not
    the external repository route."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    _listing(monkeypatch, entries=[{"type": "directory", "path": "packs/"},
                                   {"type": "file", "path": "packs/model.gguf", "size": 10, "lfs": {"oid": "a" * 64, "size": 10}}],
             sums=None)
    with pytest.raises(SystemExit) as raised:
        S.photon_format(S.model_ref("https://huggingface.co/" + _REPO + "/tree/main/packs"))
    assert raised.value.code == 1
    assert "holds no .photon file" in capsys.readouterr().out


def test_a_named_file_that_is_not_a_container_is_none(monkeypatch):
    """Stage C: a `#<path>` on a file that is not a `.photon` is not a container and not the Qwen4 route: `None`, so
    the caller says what the address is."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    _listing(monkeypatch, entries=[{"type": "file", "path": "README.md", "size": 10},
                                   {"type": "file", "path": "SHA256SUMS", "size": 101}], sums=None)
    assert S.photon_format(S.model_ref("hf:" + _REPO + "#README.md")) is None


def test_a_private_repository_says_so_in_one_line(monkeypatch, capsys):
    """Stage B + the owner's rule: a 401 / 403 is a repository that is not public - one plain line, no token value
    anywhere, and `None` (the caller goes on as the external repository it is)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    _listing(monkeypatch, status=403)
    assert S.photon_format(S.model_ref("https://huggingface.co/" + _REPO)) is None
    out = capsys.readouterr().out
    assert "private or gated (HTTP 403)" in out and "HF_TOKEN" in out
    assert "hf_" not in out and "token=" not in out.lower()


def test_a_repository_that_is_not_there_is_named(monkeypatch, capsys):
    """Stage B: a 404 is a repository (or a revision) that is not there - one plain line naming the revision."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    _listing(monkeypatch, status=404)
    assert S.photon_format(S.model_ref("https://huggingface.co/" + _REPO)) is None
    assert "no repository at revision main" in capsys.readouterr().out


def test_a_repository_without_sums_is_checked_against_the_header(monkeypatch, capsys):
    """Stage D: no `SHA256SUMS` in the repository is not a failure and is said once: the container is checked
    against the SHA-256 the header declares (the members' own hashes)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    _listing(monkeypatch, sums=None)
    fmt = S.photon_format(S.model_ref("https://huggingface.co/" + _REPO))
    assert fmt is not None and fmt.sums == ()
    _boxed_box(Path(tempfile.mkdtemp(prefix="strata-photon-sums-")), monkeypatch)
    S.photon_read(f"https://huggingface.co/{_REPO}/resolve/main/Inkling2-mini-unlock-PHOTON.photon")
    assert "SHA256SUMS: the repository names none" in capsys.readouterr().out


def test_a_repository_with_sums_is_checked_whole_after_the_download(tmp_path, monkeypatch):
    """Stage D: a repository that publishes a `SHA256SUMS` has its container hashed against that line before any
    member is cut out of it - through `verify_sha256()`, so the 17.6 GB hash shows progress and is skipped when it is
    already whole (the finish mark).  No line for the file, and no format at all, hash nothing."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    _listing(monkeypatch)
    checked: list = []
    monkeypatch.setattr(S, "verify_sha256", lambda path, size, sha, **kw: checked.append((str(path), size, sha)))
    box = tmp_path / "Inkling2-mini-unlock-PHOTON.photon"
    box.write_bytes(b"B" * 64)
    fmt = S.photon_format(S.model_ref("https://huggingface.co/" + _REPO))
    assert fmt is not None
    S.photon_verify_box({"format": fmt}, box, 17643048960)
    assert checked == [(str(box), 17643048960, "5" * 64)], checked
    checked.clear()
    S.photon_verify_box({"format": fmt}, tmp_path / "other.photon", 10)
    assert checked == [], checked
    checked.clear()
    S.photon_verify_box({"format": None}, box, 10)
    assert checked == [], checked


def test_photon_containers_orders_by_name_and_not_by_size(monkeypatch):
    """Stage C: `photon_containers()` is the order `photon_pick()` reads - the file's own name and nothing else: an
    LFS pointer's `sha256` does not sort it, a directory and another file are not containers."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    files = [S.RepoFile("z.photon", 10, "z" * 64, "file"), S.RepoFile("a.photon", 20, "a" * 64, "file"),
             S.RepoFile("notes.md", 5, "", "file"), S.RepoFile("packs", 0, "", "directory")]
    assert [f.path for f in S.photon_containers(files)] == ["a.photon", "z.photon"]
    assert S.photon_single_file(files) is None                       # two of them: not the single-file format
    assert S.photon_single_file([files[1]]).name == "photon-single"
    assert S.photon_single_file([files[2]]) is None


def test_a_blob_address_is_read_from_its_folder_list_not_from_the_file(monkeypatch):
    """The tree API answers 404 for a file, so a `blob/` address of the container is found in the list of the folder
    it sits in, and the SHA256SUMS beside it is read too (the owner's blob/ run of 2026-12-17)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S

    seen = _listing(monkeypatch)
    page = "https://huggingface.co/" + _REPO
    fmt = S.photon_format(S.model_ref(page + "/blob/main/Inkling2-mini-unlock-PHOTON.photon"))
    assert fmt is not None, seen
    assert fmt.urls == (f"{page}/resolve/main/Inkling2-mini-unlock-PHOTON.photon",), fmt.urls
    assert fmt.sums, "the SHA256SUMS beside the file is read from the same folder list"
    assert not any(u.endswith("/tree/main/Inkling2-mini-unlock-PHOTON.photon") for u in seen), seen


def test_a_repository_page_at_the_model_question_takes_the_photon_route(tmp_path, monkeypatch):
    """The page URL pasted at the model question (ask() hands it on as "url:<address>") is read as an address and
    its container is the model: the owner's run after --update went to the Qwen4 route because the "url:" marker was
    read as part of the address.  The route is handed the container's own download address, not the page."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S
    install_seen: list = []
    handed: list = []

    def stub_install(a, family, *rest, **kw):
        handed.append((a.model, family))
        install_seen.append(("install_inkling2", (a, family)))
        return 0

    _boxed(tmp_path, monkeypatch, "Inkling2-mini-unlock-PHOTON.photon", header=published_header(), data=False)
    monkeypatch.setattr(S, "_PHOTON_REF_CACHE", {})
    page = "https://huggingface.co/" + _REPO
    code, out = _run_main(tmp_path, monkeypatch, ["setup.py"], answer=page,      # as typed; ask() makes it "url:<page>"
                          install_seen=install_seen, extra={"install_inkling2": stub_install})
    assert code == 0, out[-3000:]
    assert [name for name, _ in install_seen] == ["inkling_photon_install", "install_inkling2"], install_seen
    assert "install_qwen4" not in [name for name, _ in install_seen]
    assert handed == [(S.PHOTON_BUILD, "inkling-2-mini")], handed
    assert S._PHOTON["box"] == "Inkling2-mini-unlock-PHOTON.photon", S._PHOTON.get("box")


def test_the_model_menu_lists_the_photon_container_by_number(tmp_path, monkeypatch):
    """Owner, 2026-12-18: "--setup の DL モデル一覧で PHOTON を標準で選べるように".  The menu has one numbered line
    for `PHOTON_MENU_REPO`, after the families, and choosing that number is the same route as typing the container's
    page: the family comes from its header, and the run goes to the PHOTON installer."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S
    from setup import (FAMILIES, HY4_FAMILIES, INKLING_FAMILIES, LING32_FAMILIES, OWN_PATH_FAMILIES,
                       QWEN4_FAMILIES, menu_families)

    fams = [f for f in menu_families(False) if not FAMILIES[f].get("feed")]
    rest = [*(f for f in OWN_PATH_FAMILIES if not OWN_PATH_FAMILIES[f].get("feed")),
            *(f for f in OWN_PATH_FAMILIES if OWN_PATH_FAMILIES[f].get("feed")),
            *(f for f in HY4_FAMILIES), *(f for f in INKLING_FAMILIES),
            *(f for f in LING32_FAMILIES), *(f for f in QWEN4_FAMILIES)]
    photon_number = str(len(fams) + len(rest) + 1)

    # the listed address is the container's page; the boxed container stands in for what that page serves
    _boxed(tmp_path, monkeypatch, "Inkling2-mini-unlock-PHOTON.photon", header=published_header(), data=False)
    install_seen: list = []
    handed: list = []

    def stub_install(a, family, gpu, hip, amd, cuda_tk, multi, port, ram, adopted):
        handed.append((a.model, family))
        install_seen.append(("install_inkling2", (a, family)))
        return 0

    code, out = _run_main(tmp_path, monkeypatch, ["setup.py"], answer=photon_number,
                          install_seen=install_seen, extra={"install_inkling2": stub_install})
    assert code == 0, out[-3000:]
    assert f"{photon_number}) " in out and S.PHOTON_MENU_TITLE in out, "the menu shows the container as a number"
    assert [name for name, _ in install_seen] == ["inkling_photon_install", "install_inkling2"], install_seen
    assert handed == [(S.PHOTON_BUILD, "inkling-2-mini")], handed


def test_the_photon_number_is_not_offered_on_an_amd_run():
    """The listed container is read by the CUDA engine's two-session path; an AMD (HIP) run is not offered it."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S
    text = (ROOT / "setup.py").read_text(encoding="utf-8")
    assert "if not hip and any(f in INKLING_FAMILIES for f in allf):" in text
    assert S.PHOTON_MENU_REPO.startswith("https://huggingface.co/") and S.PHOTON_ENV == {"STRATA_PHOTON_HIERARCHY": "1"}


def test_a_setup_run_again_keeps_a_photon_switch_the_person_turned_off(tmp_path):
    """`STRATA_PHOTON_HIERARCHY` is setup's own entry: a re-run refreshes it to "1", but a "0" the person wrote is kept
    (`SETUP_ENV_VALUES`), and a `STRATA_DEBUG` of their own is carried over untouched."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import setup as S
    new = {"model_name": "inkling-2-mini-x", "env": dict(S.PHOTON_ENV)}
    S.carry_over({"env": {"STRATA_PHOTON_HIERARCHY": "0", "STRATA_DEBUG": "1"}}, new)
    assert new["env"]["STRATA_PHOTON_HIERARCHY"] == "0", new["env"]
    assert new["env"]["STRATA_DEBUG"] == "1", new["env"]
    again = {"model_name": "inkling-2-mini-x", "env": dict(S.PHOTON_ENV)}
    S.carry_over({"env": {"STRATA_PHOTON_HIERARCHY": "1"}}, again)
    assert again["env"] == {"STRATA_PHOTON_HIERARCHY": "1"}, again["env"]
