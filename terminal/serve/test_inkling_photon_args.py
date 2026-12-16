"""The run config's `"photon"` key turned into the engine's own `--photon` (owner, 2026-12-16).

`serve/inkling_kind.photon_args` is the one place that decides what an engine is started with for a PHOTON model.
Three of its rules are checked here, each with a stub program or a stub folder of its own (no network, no engine, no
model):

* item 2 - `"on"` is a decision: an engine that cannot read a container, or a run config with no container on the
  disk, stops with one reason line (`PhotonRefused`, a `ValueError`, which `serve/server.py` turns into a
  `[strata] config ...` line and a non-zero exit code) instead of starting the plain model.  `"auto"` and `"off"`
  keep the older behaviour.
* item 3 - the third way of finding a container (`*.photon` beside the model file) picks one only when the folder
  holds exactly one; two or more are answered as a list and named in the reason.
* item 4 - `program_takes` reads an option's name out of the program's bytes, and a name that runs on
  (`--photon-strict`, `--photon_dir`) is another option, not an answer.

    python -m pytest serve/test_inkling_photon_args.py
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import inkling_kind as K  # noqa: E402


class PhotonRules(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._n = 0
        self.addCleanup(self._rm)

    def _rm(self):
        for root, dirs, files in os.walk(self.tmp, topdown=False):
            for f in files:
                os.unlink(os.path.join(root, f))
            for d in dirs:
                os.rmdir(os.path.join(root, d))
        os.rmdir(self.tmp)

    def exe(self, *options: str) -> str:
        """A stub program whose bytes carry the option names `options`, the way a string table holds them (NUL
        between two names, nothing after the last one but the end of the file).  One file per set of names, named
        after them: an option such as `--photon/2` carries a character Windows will not put in a file name."""
        key = "".join(c if c.isalnum() else "-" for c in " ".join(options)).strip("-") or "bare"
        p = self.tmp / ("strata-inkling-" + key + ".exe")
        p.write_bytes(b"MZ\x00" + b"\x00".join(o.encode("utf-8") for o in options) + b"\x00")
        return str(p)

    def model(self, *boxes: str) -> tuple[str, str]:
        """(the model file `--native` names, its folder), with `boxes` written beside it.  Each call makes a folder of
        its own, so two calls never share one and the third way of finding a container has something to look at."""
        self._n += 1
        tag = "".join(sorted(b.replace(".photon", "") for b in boxes)) or "none"
        folder = self.tmp / ("models-%d-%s" % (self._n, tag))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "base.gguf").write_bytes(b"\x00" * 16)
        for box in boxes:
            (folder / box).write_bytes(b"PHOTON1\n")
        return str(folder / "base.gguf"), str(folder)

    def run_args(self, cfg: dict, exe: str | None) -> tuple[list[str] | Exception, str]:
        """`photon_args` and whatever it printed: `(the arguments, or the exception, the lines it said)`."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                return K.photon_args(cfg, exe), out.getvalue()
            except K.PhotonRefused as e:
                return e, out.getvalue()

    # ---- item 4: an option's name is read out of the program's own bytes -------------------------------------------

    def test_a_whole_option_name_is_the_answer_and_a_longer_one_is_not(self):
        takes = self.exe("--photon", "--vision-reader")
        self.assertTrue(K.program_takes(takes, K.PHOTON_FLAG_BYTES))
        self.assertTrue(K.program_takes(takes, K.READER_FLAG_BYTES))
        self.assertTrue(K.photon_takes_flag(takes))
        self.assertTrue(K.takes_reader(takes))

        for name in ("--photon-strict", "--photon_dir", "--photon/2", "--photon4", "--photonX"):
            longer = self.exe(name)
            self.assertFalse(K.program_takes(longer, K.PHOTON_FLAG_BYTES),
                             f"{name} is another option, not --photon")
            self.assertFalse(K.photon_takes_flag(longer), name)
        self.assertFalse(K.takes_reader(self.exe("--vision-reader-gpu")))

    def test_the_option_is_found_wherever_it_sits_and_the_end_of_a_file_answers(self):
        self.assertTrue(K.program_takes(self.exe("--native", "--photon", "--serve"), K.PHOTON_FLAG_BYTES))
        self.assertTrue(K.program_takes(self.exe("--photon", "--vision-reader"), K.PHOTON_FLAG_BYTES))
        self.assertFalse(K.program_takes(self.exe("--native", "--serve"), K.PHOTON_FLAG_BYTES))
        # the name at the very end of the file is a whole name: nothing follows it
        end = self.tmp / "ends-here.exe"
        end.write_bytes(b"MZ\x00--photon")
        self.assertTrue(K.program_takes(str(end), K.PHOTON_FLAG_BYTES))
        self.assertFalse(K.photon_takes_flag(self.exe("--photon-mode", "--photon_dir")))   # both run on: no

    def test_a_program_that_cannot_be_read_is_no(self):
        self.assertFalse(K.program_takes(str(self.tmp / "no-such-engine.exe"), K.PHOTON_FLAG_BYTES))
        self.assertFalse(K.program_takes(None, K.PHOTON_FLAG_BYTES))
        self.assertFalse(K.photon_takes_flag(str(self.tmp / "no-such-engine.exe")))

    # ---- item 3: the folder beside the model names at most one container -------------------------------------------

    def test_one_container_beside_the_model_is_taken_and_two_are_named_not_picked(self):
        one, folder = self.model("sample.photon")
        self.assertEqual(K.photon_box_of({"args": ["--native", one]}), str(Path(folder) / "sample.photon"))
        self.assertEqual([Path(p).name for p in K.photon_box_beside({"args": ["--native", one]})], ["sample.photon"])

        two, folder = self.model("a.photon", "b.photon")
        self.assertIsNone(K.photon_box_of({"args": ["--native", two]}), "two containers: no coin toss")
        self.assertEqual([Path(p).name for p in K.photon_box_beside({"args": ["--native", two]})],
                         ["a.photon", "b.photon"])

        none, folder = self.model()
        self.assertIsNone(K.photon_box_of({"args": ["--native", none]}))
        self.assertEqual(K.photon_box_beside({"args": ["--native", none]}), [])
        self.assertEqual(K.photon_box_beside({"args": ["--native"]}), [])

    def test_a_named_container_wins_over_the_folder(self):
        two, folder = self.model("a.photon", "b.photon")
        key = {"photon_container": str(Path(folder) / "b.photon"), "args": ["--native", two]}
        self.assertEqual(K.photon_box_of(key), str(Path(folder) / "b.photon"))
        old = {"args": ["--native", two, "--photon", str(Path(folder) / "a.photon")]}   # an install of an earlier Strata
        self.assertEqual(K.photon_box_of(old), str(Path(folder) / "a.photon"))
        self.assertEqual(K.photon_box_of({"args": ["--native", two, "--photon", "https://hf.co/x.photon"]}), None)

    # ---- item 2: "on" is a decision ---------------------------------------------------------------------------------

    def test_off_is_the_untouched_path_on_every_engine(self):
        with_box, empty = self.model("sample.photon")[0], self.model()[0]      # a container beside the model, none
        for exe in (self.exe("--photon"), self.exe("--vision-reader"), None):
            for box in (with_box, empty):
                got, said = self.run_args({"photon": "off", "args": ["--native", box]}, exe)
                self.assertEqual(got, [], (exe, box))
                self.assertEqual(said, "")

    def test_auto_keeps_running_the_plain_model(self):
        takes, plain = self.exe("--photon"), self.exe("--vision-reader")
        box, folder = self.model("sample.photon")
        empty = self.model()[0]
        box_path = str(Path(folder) / "sample.photon")

        self.assertEqual(self.run_args({"args": ["--native", box]}, takes)[0], ["--photon", box_path])
        self.assertEqual(self.run_args({"args": ["--native", box]}, plain)[0], [])
        self.assertEqual(self.run_args({"args": ["--native", empty]}, takes)[0], [])
        # one plain line where the engine cannot read a container, and one where there is none
        self.assertIn("cannot read a PHOTON container", self.run_args({"args": ["--native", box]}, plain)[1])
        self.assertIn('"photon" is on but no .photon container', self.run_args({"args": ["--native", empty]}, takes)[1])
        # nothing is said for a config with no opinion and no container anywhere (a plain model, no PHOTON at all)
        self.assertEqual(self.run_args({"args": ["--native", empty]}, plain), ([], ""))
        # a value that is not one of the three is "auto", and "auto" is not a refusal
        self.assertEqual(self.run_args({"photon": "yes", "args": ["--native", empty]}, takes)[0], [])

    def test_on_with_an_engine_that_reads_no_container_stops(self):
        got, said = self.run_args({"photon": "on", "args": ["--native", self.model("sample.photon")[0]]},
                                  self.exe("--vision-reader"))
        self.assertIsInstance(got, K.PhotonRefused)
        self.assertIsInstance(got, ValueError)                       # what serve/server.py turns into a stop
        self.assertEqual(len(str(got).splitlines()), 1)              # one reason line
        self.assertIn('"photon" is on', str(got))
        self.assertIn("cannot read a PHOTON container", str(got))
        self.assertEqual(said, "", "the reason is the exception's own, not a second line")
        with self.assertRaises(K.PhotonRefused):                     # and engine_args passes it on
            K.engine_args({"photon": "on", "args": ["--native", "m.strata"], "drafting": "off"},
                          self.exe("--vision-reader"), announce=False)

    def test_on_with_no_container_stops_and_names_what_is_beside_the_model(self):
        got, _ = self.run_args({"photon": "on", "args": ["--native", self.model()[0]]}, self.exe("--photon"))
        self.assertIsInstance(got, K.PhotonRefused)
        self.assertIn("none is on the disk", str(got))

        two = self.model("a.photon", "b.photon")[0]
        got, _ = self.run_args({"photon": "on", "args": ["--native", two]}, self.exe("--photon"))
        self.assertIsInstance(got, K.PhotonRefused)
        self.assertIn("2 are beside the model", str(got))
        self.assertIn("a.photon, b.photon", str(got))
        self.assertIn("the run config has to say which one it is", str(got))
        self.assertEqual(len(str(got).splitlines()), 1)

    def test_on_hands_the_container_over_when_both_are_there(self):
        takes = self.exe("--photon")
        box, folder = self.model("sample.photon")
        box_path = str(Path(folder) / "sample.photon")
        self.assertEqual(self.run_args({"photon": "on", "args": ["--native", box]}, takes)[0], ["--photon", box_path])
        # a container an older install left in "args" is a container, and `"on"` keeps it
        old = {"photon": "on", "args": ["--native", box, "--photon", box_path]}
        self.assertEqual(self.run_args(old, takes)[0], ["--photon", box_path])


if __name__ == "__main__":
    unittest.main()
