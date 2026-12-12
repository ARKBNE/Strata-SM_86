"""The adopted model benchmarks (UkisAI/Benchmark_configs): the fetch, the run folder, the score keep and the
compare, against a fake Strata server and a fake benchmark script.  Light: no GPU, no model weights, no download
(the zip is built in the test), a few seconds.

    python -X utf8 -m pytest tests/terminal/test_strata_bench_repo.py
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.parse
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import strata_bench_repo as BR  # noqa: E402


class FakeStrata(ThreadingHTTPServer):
    """Speaks the two endpoints the benchmark tool reads: /health and /v1/models."""
    daemon_threads = True

    def __init__(self, model: str = "fake-model"):
        super().__init__(("127.0.0.1", 0), Handler)
        self.model = model
        self.requests = []
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def stop(self):
        self.shutdown()
        self.server_close()

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"


class Handler(BaseHTTPRequestHandler):
    server: FakeStrata

    def log_message(self, *args):
        pass

    def _send(self, doc):
        blob = json.dumps(doc).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/health":
            return self._send({"service": "strata", "loaded": True})
        if path == "/v1/models":
            return self._send({"data": [{"id": self.server.model}]})
        return self._send({"error": "no such endpoint"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.server.requests.append(json.loads(self.rfile.read(length) or b"{}"))
        return self._send({"choices": [{"message": {"content": "B"}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 3, "completion_tokens": 1}})


#: one upstream-shaped benchmark: prompts, one answer each, a score file (common.py's report(), reduced)
FAKE_SCRIPT = '''
import json, os, sys
out = sys.argv[sys.argv.index("--out") + 1]
base = sys.argv[sys.argv.index("--api-base") + 1]
model = sys.argv[sys.argv.index("--model") + 1]
os.makedirs(out + "/raw", exist_ok=True)
score = dict(benchmark="fake", model=model, mean=50.0, per_seed={"0": 50.0}, n=2, errors=0, truncated=0,
             mean_output_tokens=12)
open(out + "/raw/s0_000.json", "w").write(json.dumps({"key": "s0_000"}))
open(out + "/status.json", "w").write(json.dumps({"benchmark": "fake", "done": 2, "total": 2}))
open(out + "/score_fake.json", "w").write(json.dumps(score))
'''


def make_zip() -> bytes:
    """A codeload-shaped zip: one top folder holding benchmarks/ (GitHub's layout)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("UkisAI-Benchmark_configs-deadbeef/benchmarks/common.py", "# shared\n")
        z.writestr("UkisAI-Benchmark_configs-deadbeef/benchmarks/gpqa.py", "print('gpqa')\n")
        z.writestr("UkisAI-Benchmark_configs-deadbeef/benchmarks/fake.py", FAKE_SCRIPT)
        z.writestr("UkisAI-Benchmark_configs-deadbeef/README.md", "# Benchmark_configs\n")
        z.writestr("UkisAI-Benchmark_configs-deadbeef/monitors/start.sh", "#!/bin/sh\n")
    return buf.getvalue()


def fake_opener(zip_bytes: bytes):
    """An opener() standing in for urllib's, answering the codeload URL with the built zip."""
    def opener(url, timeout=None):
        assert url.startswith("https://codeload.github.com/"), url
        blob = zip_bytes

        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return Resp(blob)

    return opener


class FetchTests(unittest.TestCase):
    def test_the_fetch_keeps_only_the_benchmarks_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            stamp = BR.fetch(base, "deadbeef", opener=fake_opener(make_zip()), say=lambda *x: None)
            folder = BR.repo_folder(base)
            self.assertEqual(stamp["commit"], "deadbeef")
            self.assertEqual(BR.read_stamp(base)["commit"], "deadbeef")
            self.assertTrue((folder / "gpqa.py").is_file())
            self.assertTrue((folder / "common.py").is_file())
            self.assertFalse((folder / "README.md").exists())     # not part of benchmarks/
            self.assertFalse((folder / "monitors").exists())
            self.assertIn("gpqa", BR.benchmarks_of(base))
            self.assertNotIn("monitors", BR.benchmarks_of(base))  # only the benchmark scripts count

    def test_a_second_fetch_of_the_same_revision_does_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            calls = []

            def opener(url, timeout=None):
                calls.append(url)
                return fake_opener(make_zip())(url, timeout)

            BR.fetch(base, "deadbeef", opener=opener, say=lambda *x: None)
            again = BR.fetch(base, "deadbeef", opener=opener, say=lambda *x: None)
            self.assertEqual(calls, [BR.CODELOAD.format(rev="deadbeef")])
            self.assertEqual(again["commit"], "deadbeef")

    def test_no_run_is_found_in_an_empty_data_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(BR.runs_index(base), {})
            self.assertEqual(BR.compare(base), [])
            self.assertIn("nothing kept", BR.compare_table([]))


class KeepRunTests(unittest.TestCase):
    def test_the_answers_and_the_score_are_kept_per_model_and_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out = base / "work"
            out.mkdir()
            (out / "raw").mkdir()
            (out / "raw" / "s0_000.json").write_text('{"key": "s0_000"}')
            (out / "score_fake.json").write_text(json.dumps({"mean": 42.0, "n": 2}))
            (out / "unrelated.txt").write_text("not kept")
            dest = BR.keep_run(out, base, "fake", "model-a", {"stamp": {"commit": "abc123"}, "flags": ["--seeds 0"]})
            self.assertTrue((dest / "raw" / "s0_000.json").is_file())
            self.assertTrue((dest / "score_fake.json").is_file())
            self.assertFalse((dest / "unrelated.txt").exists())
            meta = json.loads((dest / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["benchmark"], "fake")
            self.assertEqual(meta["model"], "model-a")
            self.assertEqual(meta["commit"], "abc123")
            self.assertEqual(meta["mean_accuracy"], 42.0)
            self.assertEqual(meta["flags"], ["--seeds 0"])
            # the same benchmark of another model is a folder of its own, and both are listed
            other = BR.keep_run(out, base, "fake", "model-b", {})
            self.assertNotEqual(dest, other)
            index = BR.runs_index(base)
            self.assertEqual(sorted(index["fake"]), ["model-a", "model-b"])


class RunAgainstAServerTests(unittest.TestCase):
    def test_a_benchmark_runs_against_a_serving_server_and_is_kept(self):
        server = FakeStrata("fake-model")
        self.addCleanup(server.stop)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = BR.repo_folder(base)
            folder.mkdir(parents=True)
            (folder / "fake.py").write_text(FAKE_SCRIPT, encoding="utf-8")
            result = BR.run_one(base, "fake", None, {}, api_key="", url=server.url, model="fake-model",
                                flags=["--seeds", "0"], say=lambda *x: None)
            self.assertEqual(result["returncode"], 0)
            meta = json.loads((result["folder"] / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["model"], "fake-model")
            self.assertEqual(meta["mean_accuracy"], 50.0)
            self.assertTrue((result["folder"] / "raw" / "s0_000.json").is_file())
            self.assertEqual(BR.compare(base)[0]["benchmark"], "fake")

    def test_a_server_that_does_not_answer_is_said_not_traced(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = BR.repo_folder(base)
            folder.mkdir(parents=True)
            (folder / "fake.py").write_text(FAKE_SCRIPT, encoding="utf-8")
            with self.assertRaises(RuntimeError):
                BR.run_one(base, "fake", None, {}, url="http://127.0.0.1:1", say=lambda *x: None)

    def test_a_missing_script_names_the_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with self.assertRaises(FileNotFoundError) as e:
                BR.run_one(base, "gpqa", None, {}, url="http://127.0.0.1:1", say=lambda *x: None)
            self.assertIn(BR.REPO, str(e.exception))


class HelpersTests(unittest.TestCase):
    def test_the_server_base_replaces_a_bind_only_host(self):
        self.assertEqual(BR.server_base("0.0.0.0", 8080), "http://127.0.0.1:8080")
        self.assertEqual(BR.server_base("::", 8080), "http://[::1]:8080")
        self.assertEqual(BR.server_base("192.168.0.5", 1234), "http://192.168.0.5:1234")

    def test_the_model_name_comes_from_the_run_config(self):
        self.assertEqual(BR.model_of({"model_name": "qwen4-35b-a3b-ud-q8_k_xl"}, Path("strata-x.json")),
                         "qwen4-35b-a3b-ud-q8_k_xl")
        self.assertEqual(BR.model_of({}, Path("strata-qwen4-35b-a3b.json")), "qwen4-35b-a3b")

    def test_a_name_that_reaches_a_file_name_is_file_safe(self):
        self.assertEqual(BR.safe_name("owner/repo"), "owner-repo")
        self.assertEqual(BR.safe_name(""), "model")

    def test_a_key_is_sent_as_the_server_reads_it(self):
        self.assertEqual(BR.usable_key("dummy"), "dummy")
        self.assertEqual(BR.usable_key("none"), "")
        self.assertEqual(BR.usable_key(["dummy", "other"]), "dummy")
        self.assertEqual(BR.usable_key(None), "")

    def test_the_data_folder_is_the_remembered_one_when_it_can_be_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "data"
            self.assertEqual(BR.data_folder({"data_dir": str(good)}, default=Path(tmp) / "fallback"), good)
            broken = Path(tmp) / "file"                    # a folder under a file cannot be made
            broken.write_text("x", encoding="utf-8")
            self.assertEqual(BR.data_folder({"data_dir": str(broken / "data")}, default=Path(tmp) / "fallback"),
                             Path(tmp) / "fallback")


class SetupWiringTests(unittest.TestCase):
    """setup.py's --bench is a thin wrapper over this tool; the names and the wrapper's job are checked here."""

    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / "setup.py").read_text(encoding="utf-8-sig")

    def test_the_flags_exist_and_the_old_offer_is_gone(self):
        for flag in ("--bench", "--bench-flag", "--bench-list", "--bench-compare"):
            self.assertIn(f'"{flag}"', self.source)
        self.assertNotIn("Run a quick benchmark now?", self.source)
        self.assertIn(BR.REPO, (ROOT / "setup.py").read_text(encoding="utf-8-sig"))

    def test_the_benchmark_packages_are_listed_for_setup(self):
        lines = (ROOT / "requirements-benchmark.txt").read_text(encoding="utf-8").splitlines()
        need = [l for l in lines if l.strip() and not l.lstrip().startswith("#")]
        self.assertIn("datasets", need)
        self.assertIn("anthropic==0.42.0", need)

    def test_the_tool_is_in_the_packaged_terminal(self):
        sys.path.insert(0, str(ROOT.parent / "tools" / "packaging"))
        import package_terminal as pt
        self.assertIn("strata_bench_repo", pt.INSTALLER_SCRIPTS)
        self.assertIn("requirements-benchmark.txt", pt.PAYLOAD)


if __name__ == "__main__":
    unittest.main()