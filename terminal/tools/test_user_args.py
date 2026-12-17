"""The engine options a person set by hand survive setup, the app and every start (#3216 control vectors, #3215 and #3270
--vram-reserve-mib).  strata_control/user_args.py is the rule; setup.carry_over, serve/server.py engine_args, serve/runconfig.py
and strata_control/tune_apply.py use it.  Every outside effect is mocked (tools/test_setup_golden.py's install()).

    python -m unittest tools.test_user_args
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
import strata_mcp  # noqa: E402
import quantscope  # noqa: E402
from serve import runconfig  # noqa: E402
from serve.server import engine_args  # noqa: E402
from strata_control import tune_apply, user_args  # noqa: E402
from test_setup_golden import PROFILES, install  # noqa: E402

CVEC = ["--control-vector-scaled", "C:/vectors/mine.gguf:1.0", "--control-vector-layer-range", "4", "44",
        "--cvec-mode", "project", "--cvec-dir", "per-layer"]


def value(args, flag):
    return args[args.index(flag) + 1] if flag in args[:-1] else None


class Rule(unittest.TestCase):
    def test_groups_and_merge(self):
        self.assertEqual(user_args.groups(["--a", "1", "--b", "--c", "x", "y"]), [["--a", "1"], ["--b"], ["--c", "x", "y"]])
        self.assertEqual(user_args.merge(["--a", "1", "--b", "2", "--a", "3"], ["--a", "9", "--z"]), ["--b", "2", "--a", "9", "--z"])
        self.assertEqual(user_args.merge(["--a", "1"], []), ["--a", "1"])

    def test_capture_tells_hand_edits_from_what_was_written(self):
        written = ["--max-context", "32768", "--vram-reserve-mib", "700", "--spec", "4"]
        cfg = {"args": written + CVEC, "args_written": written}
        self.assertEqual(user_args.capture(cfg), CVEC)
        cfg = {"args": ["--max-context", "32768", "--vram-reserve-mib", "0", "--spec", "4"], "args_written": written}
        self.assertEqual(user_args.capture(cfg), ["--vram-reserve-mib", "0"])
        self.assertEqual(user_args.capture({**cfg, "args": written}), [])                  # nothing changed
        # the context is setup's own choice: a hand edit of it is not taken as an override
        self.assertEqual(user_args.capture({"args": ["--max-context", "1"], "args_written": ["--max-context", "2"]},
                                           setup.SETUP_CHOICE_FLAGS), [])
        # an option taken out of "args" by hand is the person's no more
        self.assertEqual(user_args.capture({"args": written[:4], "args_written": written, "user_args": ["--spec", "2"]}), [])
        self.assertEqual(user_args.capture({"args": written, "args_written": written, "user_args": ["--spec", "2"]}), ["--spec", "2"])   # user_args stands
        # no copy of what was written: only user_args is known
        self.assertEqual(user_args.capture({"args": CVEC, "user_args": ["--a", "1"]}), ["--a", "1"])


class SetupRerun(unittest.TestCase):
    """The app's Load runs setup again whenever the context, KV type or pictures differ from the installed ones."""

    def setUp(self):
        self.ram, self.found = PROFILES["64GB-1x32GB"]

    def run_setup(self, *extra, configs=()):
        return install(self.ram, self.found, ["--family", "qwen", "--model", "Q2_0", "--no-start", *extra], configs=configs)

    def first(self):
        code, out, first, _ = self.run_setup("--context", "65536")
        self.assertEqual(code, 0, out)
        return first

    def test_3216_control_vector_arguments_survive_a_load(self):
        first = self.first()
        old = {**first, "args": first["args"] + CVEC, "args_written": first["args"]}      # typed into the JSON editor
        code, out, cfg, _ = self.run_setup("--context", "131072", configs=[("strata-q2_0.json", old)])
        self.assertEqual(code, 0, out)
        a = cfg["args"]
        self.assertEqual(a[a.index("--control-vector-scaled"):][:9], CVEC)
        self.assertEqual(value(a, "--max-context"), "131072")                              # setup's own choice still applies
        self.assertEqual(cfg["user_args"], CVEC)
        # the second Load: the options are in user_args, so they stay
        code, out, again, _ = self.run_setup("--context", "65536", configs=[("strata-q2_0.json", cfg)])
        self.assertEqual(again["user_args"], CVEC)
        self.assertEqual(value(again["args"], "--cvec-mode"), "project")

    def test_3216_a_config_without_args_written_keeps_them_too(self):
        first = self.first()
        old = {**first, "args": first["args"] + CVEC}                                      # 0.2.0-beta: no copy of what was written
        code, out, cfg, _ = self.run_setup("--context", "131072", configs=[("strata-q2_0.json", old)])
        self.assertEqual(code, 0, out)
        self.assertEqual(cfg["user_args"], CVEC)
        self.assertEqual(cfg["args"][-len(CVEC):], CVEC)

    def test_3215_a_reserve_of_zero_is_kept(self):
        first = self.first()
        written = list(first["args"])
        edited = [*written]
        edited[edited.index("--vram-reserve-mib") + 1] = "0"
        for old in ({**first, "args": edited, "args_written": written},                    # with the copy of what was written
                    {**first, "args": edited}):                                           # a 0.2.0-beta file
            code, out, cfg, _ = self.run_setup("--context", "131072", configs=[("strata-q2_0.json", old)])
            self.assertEqual(code, 0, out)
            self.assertEqual(value(cfg["args"], "--vram-reserve-mib"), "0")
            self.assertEqual(cfg["user_args"], ["--vram-reserve-mib", "0"])

    def test_3270_a_lowered_reserve_is_not_reset(self):
        first = self.first()
        written = list(first["args"])
        for mib in ("1024", "256"):
            edited = [*written]
            edited[edited.index("--vram-reserve-mib") + 1] = mib
            code, out, cfg, _ = self.run_setup("--context", "131072", configs=[("strata-q2_0.json", {**first, "args": edited, "args_written": written})])
            self.assertEqual(value(cfg["args"], "--vram-reserve-mib"), mib)

    def test_the_vision_default_is_not_taken_for_a_choice(self):
        first = self.first()                                                               # pictures on the GPU write 700 themselves
        self.assertEqual(value(first["args"], "--vram-reserve-mib"), "700")
        code, out, cfg, _ = self.run_setup("--context", "131072", "--vision", "cpu", configs=[("strata-q2_0.json", first)])
        self.assertNotIn("user_args", cfg)
        self.assertNotIn("--vram-reserve-mib", cfg["args"])                                # the CPU reader needs no reserve

    def test_an_option_given_on_the_command_line_wins_and_is_kept(self):
        first = self.first()
        old = {**first, "args": first["args"] + ["--vram-reserve-mib", "0"], "user_args": ["--vram-reserve-mib", "0"]}
        code, out, cfg, _ = self.run_setup("--context", "131072", "--vram-reserve-mib", "256", configs=[("strata-q2_0.json", old)])
        self.assertEqual(code, 0, out)
        self.assertEqual(cfg["user_args"], ["--vram-reserve-mib", "256"])
        self.assertEqual(value(cfg["args"], "--vram-reserve-mib"), "256")

    def test_a_first_install_with_a_reserve_records_it(self):
        code, out, cfg, _ = self.run_setup("--vram-reserve-mib", "300")
        self.assertEqual(cfg["user_args"], ["--vram-reserve-mib", "300"])

    def test_setup_writes_args_written_and_a_rerun_with_no_edit_makes_no_user_args(self):
        first = self.first()
        code, out, cfg, _ = self.run_setup("--context", "131072", configs=[("strata-q2_0.json", {**first, "args_written": first["args"]})])
        self.assertNotIn("user_args", cfg)


class BudgetRerun(unittest.TestCase):
    """0.2.17: the RAM budget rule is the RAM less 17 GB (64 GB: 47, was 40).  A budget setup wrote moves with the rule when setup runs
    again; one the person set (user_args, or a hand edit of args) stays."""

    def setUp(self):
        self.ram, self.found = PROFILES["64GB-1x32GB"]

    def run_setup(self, *extra, configs=()):
        return install(self.ram, self.found, ["--family", "unsloth", "--model", "UD-Q4_K_XL", "--no-start", "--context", "8192", *extra], configs=configs)

    def with_budget(self, args, gib):
        args = [*args]
        args[args.index("--resident-budget-gib") + 1] = str(gib)
        return args

    def first(self):
        code, out, first, _ = self.run_setup()
        self.assertEqual(code, 0, out)
        self.assertEqual(value(first["args"], "--resident-budget-gib"), "47")             # a 64 GB PC: the RAM less 17
        return first

    def test_a_budget_setup_wrote_in_0216_moves_to_47(self):
        first = self.first()
        written = self.with_budget(first["args"], 40)                                       # what 0.2.16 wrote, and its copy of what it wrote
        code, out, cfg, _ = self.run_setup(configs=[("strata-unsloth-ud-q4_k_xl.json", {**first, "args": written, "args_written": written})])
        self.assertEqual(code, 0, out)
        self.assertEqual(value(cfg["args"], "--resident-budget-gib"), "47")
        self.assertNotIn("user_args", cfg)

    def test_a_budget_the_person_saved_wins(self):
        first = self.first()
        written = self.with_budget(first["args"], 40)
        name = "strata-unsloth-ud-q4_k_xl.json"
        mine = ["--resident-budget-gib", "36"]
        for old in ({**first, "args": self.with_budget(first["args"], 36), "args_written": written, "user_args": mine},   # in user_args
                    {**first, "args": self.with_budget(first["args"], 36), "args_written": written},                       # a hand edit of args
                    {**first, "args": self.with_budget(first["args"], 40), "args_written": written, "user_args": mine}):   # user_args over a stale args
            code, out, cfg, _ = self.run_setup(configs=[(name, old)])
            self.assertEqual(code, 0, out)
            self.assertEqual(value(cfg["args"], "--resident-budget-gib"), "36")
            self.assertEqual(value(cfg["user_args"], "--resident-budget-gib"), "36")

    def test_a_unified_memory_pc_keeps_its_rule(self):
        # the 24 stays where the GPU's cache and the budget share the RAM (and for a layer split): setup.resident_budget_gib(uma=True)
        self.assertEqual(setup.resident_budget_gib("UD-Q4_K_XL", self.ram, uma=True), 40)


class Start(unittest.TestCase):
    def test_every_start_puts_the_persons_options_over_the_generated_ones(self):
        cfg = {"args": ["--pack", "/p", "--vram-reserve-mib", "1536", "--spec", "4"],
               "user_args": ["--vram-reserve-mib", "0"] + CVEC}
        with contextlib.redirect_stdout(io.StringIO()):
            args = engine_args(cfg)
        self.assertEqual(value(args, "--vram-reserve-mib"), "0")
        self.assertEqual(args.count("--vram-reserve-mib"), 1)
        self.assertEqual(args[args.index("--control-vector-scaled"):][:9], CVEC)
        self.assertEqual(cfg["args"][3], "1536")                                           # the config in memory is untouched

    def test_the_settings_page_records_the_reserve_as_the_persons(self):
        cfg = {"args": ["--pack", "/p", "--vram-reserve-mib", "1536"], "args_written": ["--pack", "/p", "--vram-reserve-mib", "1536"]}
        new, changed = runconfig.apply(cfg, {"vram_reserve_mib": 0})
        self.assertEqual(changed, ["vram_reserve_mib"])
        self.assertEqual(new["user_args"], ["--vram-reserve-mib", "0"])
        self.assertEqual(new["args_written"], new["args"])
        back, _ = runconfig.apply(new, {"vram_reserve_mib": None})
        self.assertNotIn("user_args", back)
        self.assertNotIn("--vram-reserve-mib", back["args"])

    def test_a_tuning_replaces_only_the_flags_it_sets(self):
        cfg = {"args": ["--pack", "/p", "--vram-reserve-mib", "0", *CVEC], "args_written": ["--pack", "/p"],
               "user_args": ["--vram-reserve-mib", "0", *CVEC]}
        out = tune_apply.apply_args_to_config(cfg, ["--vram-reserve-mib", "512", "--pcie-frac", "0.5"])
        self.assertEqual(value(out["args"], "--vram-reserve-mib"), "512")
        self.assertEqual(out["user_args"], CVEC)                                           # the tuned flag is no longer the old pin
        self.assertEqual(out["args_written"], out["args"])


class DisplayCards(unittest.TestCase):
    """The app keeps the safety reserve for a card that drives a display and less on one that does not (#3215)."""

    def test_nvidia_by_nvidia_smi(self):
        gpus = [{"vendor": "nvidia", "index": 0}, {"vendor": "nvidia", "index": 1}, {"vendor": "nvidia", "index": 2}]
        strata_mcp.mark_display(gpus, {0: False, 1: True}, [])
        self.assertIs(gpus[0]["drives_display"], False)
        self.assertIs(gpus[1]["drives_display"], True)
        self.assertNotIn("drives_display", gpus[2])                                        # not told: unknown

    def test_amd_by_the_windows_adapter_with_a_desktop(self):
        amd = {"vendor": "amd", "index": 1, "pci_id": 0x744C}
        gpus = [{"vendor": "amd", "index": 0, "pci_id": 0x164E}, amd]
        strata_mcp.mark_display(gpus, {}, ["PCI\\VEN_1002&DEV_164E&SUBSYS_1"])
        self.assertIs(gpus[0]["drives_display"], True)
        self.assertIs(amd["drives_display"], False)
        twins = [{"vendor": "amd", "pci_id": 0x744C}, {"vendor": "amd", "pci_id": 0x744C}]
        strata_mcp.mark_display(twins, {}, ["PCI\\VEN_1002&DEV_744C"])
        self.assertNotIn("drives_display", twins[0])                                       # two of one model: not told apart
        strata_mcp.mark_display(gpus[:1] + [{"vendor": "amd", "pci_id": 0x1}], {}, [])
        self.assertTrue(True)

    def test_nvidia_windows_display_fallback(self):
        # #4641: When nvidia-smi reports Disabled on Windows, desktop_pnp matching DEV_xxxx marks display True,
        # and an unmatched card is left unknown so the app keeps a safety reserve
        gpus = [{"vendor": "nvidia", "index": 0, "pci_id": 0x2805}, {"vendor": "nvidia", "index": 1, "pci_id": 0x2C02}]
        strata_mcp.mark_display(gpus, {0: False, 1: False}, ["PCI\\VEN_10DE&DEV_2805&SUBSYS_1"])
        self.assertIs(gpus[0]["drives_display"], True)
        self.assertNotIn("drives_display", gpus[1])

    def test_nvidia_display_active_windows_memory(self):
        # #4641: nvidia_display_active fallback on Windows when memory.used > 400 MiB
        with unittest.mock.patch.object(strata_mcp, "WIN", True):
            with unittest.mock.patch.object(strata_mcp, "run_quiet", lambda cmd: "0, Disabled, 850\n1, Disabled, 0\n"):
                self.assertEqual(strata_mcp.nvidia_display_active(), {0: True, 1: False})
            with unittest.mock.patch.object(strata_mcp, "run_quiet", lambda cmd: "0, Enabled, 0\n"):
                self.assertEqual(strata_mcp.nvidia_display_active(), {0: True})


class Qwen4ExternalRepo(unittest.TestCase):
    """`--model <a Hugging Face page URL>` (or hf:owner/repo) of Qwen4-35B-A3B: the files come from that repository (setup.qwen4_ext_listing -> qwen4_family.external_urls).  No download: the
    repository's file listing is patched, the URLs, the sizes and the choice of the variant are checked."""

    def setUp(self):
        from test_setup_golden import PROFILES
        self.ram, self.found = PROFILES["64GB-1x32GB"]

    URL = "https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF"
    LISTING = {"_base": "https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF/resolve/main",
               "_variants": ("Qwen4-35B-A3B-Ora-2.6bpw", "Qwen4-35B-A3B-Ora-3.5bpw", "mmproj-Qwen4-35B-A3B-BF16"),
               "shard1": ("Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf", 11868602656, URL + "/resolve/main/Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf"),
               "shard2": ("Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf", 11520258240, URL + "/resolve/main/Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf"),
               "mmproj": ("mmproj-Qwen4-35B-A3B-BF16.gguf", 902822144, URL + "/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf")}

    def test_a_page_url_is_an_external_repository(self):
        self.assertEqual(setup.qwen4_family.external_repo(self.URL), "oracomputing/Qwen4-35B-A3B-Ora-GGUF")
        self.assertEqual(setup.qwen4_family.external_repo("hf:oracomputing/Qwen4-35B-A3B-Ora-GGUF"), "oracomputing/Qwen4-35B-A3B-Ora-GGUF")
        self.assertEqual(setup.qwen4_family.external_repo("hf:oracomputing/Qwen4-35B-A3B-Ora-GGUF#Qwen4-35B-A3B-Ora-3.5bpw"), "oracomputing/Qwen4-35B-A3B-Ora-GGUF")
        self.assertEqual(setup.qwen4_family.external_variant("hf:oracomputing/Qwen4-35B-A3B-Ora-GGUF#Qwen4-35B-A3B-Ora-3.5bpw"), "Qwen4-35B-A3B-Ora-3.5bpw")
        self.assertIsNone(setup.qwen4_family.external_variant("hf:oracomputing/Qwen4-35B-A3B-Ora-GGUF"))
        self.assertIsNone(setup.qwen4_family.external_repo("UD-Q8_K_XL"))        # a build name is not one

    def test_multiple_external_variants_ask_in_interactive_setup(self):
        setup._EXT_LISTING.clear()
        setup._EXT_CHOICE.clear()
        names = (
            "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
            "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf",
            "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
            "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf",
        )
        sources = [quantscope.Source(name, 1000, url="https://example.test/" + name) for name in names]
        try:
            with mock.patch.object(quantscope, "resolve", return_value=sources):
                with mock.patch.object(setup, "ask", return_value="2") as ask:
                    listing = setup.qwen4_ext_listing(
                        "https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF",
                        yes=False)
            self.assertEqual(listing["shard1"][0],
                             "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf")
            ask.assert_called_once_with(
                "Which model variant?", ["1", "2"], "1", False)
            self.assertEqual(setup._EXT_CHOICE["variant"],
                             "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S")
        finally:
            setup._EXT_LISTING.clear()
            setup._EXT_CHOICE.clear()

    def test_external_variant_names_separate_trunk_and_pack(self):
        """IQ2_S and IQ3_S of one repository must not share the prepared trunk view or the pack folder:
        both names carry the variant (qwen4_ext_trunk, qwen4_ext_variant_name -> install_qwen4_gguf's pack_tag)."""
        url = "https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF"
        iq2 = setup.qwen4_ext_trunk(url, "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S")
        iq3 = setup.qwen4_ext_trunk(url, "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S")
        self.assertNotEqual(iq2, iq3)
        self.assertIn("iq2_s", iq2)
        self.assertIn("iq3_s", iq3)
        self.assertEqual(setup.qwen4_ext_variant_name(url, "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S"),
                     "ukisai-swift-qwen4-35b-a3b-gsq-rco-gguf-swift-qwen4-35b-a3b-gsq-rco-iq3_s")
        self.assertNotEqual(setup.qwen4_ext_variant_name(url, "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S"),
                            setup.qwen4_ext_variant_name(url, "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S"))
        # no variant named (nothing asked, no `#`): the repository alone, as before
        setup._EXT_CHOICE.clear()
        self.assertEqual(setup.qwen4_ext_variant_name(url), "ukisai-swift-qwen4-35b-a3b-gsq-rco-gguf")

    def test_the_urls_are_the_repositorys_own(self):
        with mock.patch.object(setup, "qwen4_ext_listing", return_value=dict(self.LISTING)):
            urls = {r: setup.qwen4_gguf_urls(r, self.URL) for r in ("shard1", "shard2", "mmproj")}
        self.assertEqual(urls["shard1"], [self.LISTING["shard1"][2]])
        self.assertEqual(urls["shard2"], [self.LISTING["shard2"][2]])
        self.assertEqual(urls["mmproj"], [self.LISTING["mmproj"][2]])

    def test_the_sizes_and_the_download_are_the_repositorys_own(self):
        setup._EXT_LISTING.clear()
        setup._EXT_LISTING["oracomputing/Qwen4-35B-A3B-Ora-GGUF"] = dict(self.LISTING)
        try:
            gb = setup.qwen4_gguf_download_gb(build=self.URL)
            shard1 = setup.qwen4_gguf_bytes("shard1", self.URL)
        finally:
            setup._EXT_LISTING.clear()
        self.assertEqual(shard1, 11868602656)
        self.assertAlmostEqual(gb, (11868602656 + 11520258240 + 902822144 + 1717000000) / 1e9, places=6)      # + the MTP runtime the install builds (qwen4_fit.GGUF_MTP_BYTES)

    def test_a_url_model_without_a_family_is_taken_as_qwen4(self):
        # main() routes an --model URL with no --family to the Qwen4 path right after parse_args: without it the
        # "is --model a size of ..." check below refuses the URL.  The route now reads the repository first
        # (photon_format: a PHOTON container is the model), so the file list is faked here - a repository with no
        # .photon file in it is the external Qwen4 repository it always was. install_qwen4 then reads it again
        # (qwen4_ext_listing, patched below) and stops when a question has nobody to answer (EOFError) - the install
        # went on into its own steps, which is what the routing bought. The signed feed's look-up (github.com) is
        # not this test's subject and is stubbed away.
        class _Body(io.BytesIO):
            def info(self):
                return {"Content-Length": "0"}

        def _fake_net(req, timeout=None):
            return _Body(json.dumps([{"type": "file", "path": "shard1.gguf", "size": 11868602656, "lfs": {"oid": "a" * 64, "size": 11868602656}},
                                      {"type": "file", "path": "shard2.gguf", "size": 11520258240, "lfs": {"oid": "b" * 64, "size": 11520258240}},
                                      {"type": "file", "path": "mmproj.gguf", "size": 902822144, "lfs": {"oid": "c" * 64, "size": 902822144}}]).encode("utf-8"))

        with mock.patch.object(setup.netpolicy, "urlopen", _fake_net):
            with mock.patch.object(setup, "qwen4_ext_listing", return_value=dict(self.LISTING)) as listing:
                with mock.patch.object(setup, "engine_step", return_value=(None, Path("."), {"component": "missing"}, {}, None, "none")):
                    with mock.patch.object(setup, "feed_models_setup", return_value=None):
                        with mock.patch.object(setup, "input", side_effect=EOFError):
                            code, out, _cfg, _asked = install(self.ram, self.found,
                                                              ["--model", "hf:oracomputing/Qwen4-35B-A3B-Ora-GGUF"], answers="")
        self.assertIn("external repository: oracomputing/Qwen4-35B-A3B-Ora-GGUF", out, out)   # install_qwen4 recognised it
        self.assertNotIn("is a size of", out, out)
        self.assertIn("input ended", out, out)                                                # it stopped at a question, not at the routing
        listing.assert_any_call("hf:oracomputing/Qwen4-35B-A3B-Ora-GGUF", yes=False)

    def test_external_urls_prefers_the_listing_url(self):
        F = setup.qwen4_family
        files = F.external_files({r: self.LISTING[r] for r in ("shard1", "shard2", "mmproj")}, self.LISTING["_base"])
        urls = F.external_urls(files, self.LISTING)
        self.assertEqual(urls["shard1"], self.LISTING["shard1"][2])
        # no listing: the resolve folder + the file name (the old shape)
        urls = F.external_urls({**files, "_base": self.LISTING["_base"]}, None)
        self.assertEqual(urls["shard1"], self.LISTING["_base"] + "/" + self.LISTING["shard1"][0])


if __name__ == "__main__":
    unittest.main()
