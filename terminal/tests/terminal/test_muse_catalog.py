"""Muse Glimmer 1.5 30B in the shared catalog (setup.OWN_PATH_FAMILIES["muse"], the strata-muse-glimmer engine path).

The family is the phase-2 text model of _tmp_audit/task-muse-glimmer-phase2.md: Meta's own GGUF
(meta-models/Muse-Glimmer-1.5-30B-GGUF), one file, no picture encoder and no draft layer yet. These tests pin the
places that read the table: the catalog's model list, the run-config name setup writes and reads back, the model ids
a client may send and the engine's architecture string. The fit figures are NOT pinned here: the family has no
measured start yet, so it has no own_path_fit inputs (own_path_fit.inputs("muse-glimmer-1.5-30b", ...) is None).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import setup
from tests.terminal.launch_support import HW_12, Home, catalog

SIZES = ["INT4-Q4_K"]


class ModelList(unittest.TestCase):
    def table(self):
        with Home():
            cat = catalog(HW_12)
            return cat, cat.strata.model_table(cat.hardware())

    def test_muse_is_a_group_of_its_own_after_ornith(self):
        _cat, table = self.table()
        order = [f["family"] for f in table]
        self.assertIn("muse", order)
        self.assertLess(order.index("ornith"), order.index("muse"))
        muse = next(f for f in table if f["family"] == "muse")
        self.assertEqual(muse["title"], "Muse Glimmer 1.5 30B")
        self.assertEqual([s["model"] for s in muse["sizes"]], SIZES)

    def test_every_size_carries_its_download_figure(self):
        _cat, table = self.table()
        muse = next(f for f in table if f["family"] == "muse")
        for s in muse["sizes"]:
            size, _sha = setup.MUSE_FILES[setup.OWN_PATH_FAMILIES["muse"]["file"].format(q=s["model"])]
            self.assertAlmostEqual(s["download_gb"], size / 1e9, delta=0.1, msg=s["model"])

    def test_setup_accepts_the_family_and_its_sizes_as_a_pair(self):
        self.assertIn("muse", setup.PREVIEW_FAMILIES)
        self.assertTrue(set(SIZES) <= set(setup.OWN_PATH_FAMILIES["muse"]["models"]))
        self.assertEqual(setup.OWN_PATH_FAMILIES["muse"]["tag"], "muse-glimmer-1.5-30b-")
        self.assertEqual(setup.OWN_PATH_FAMILIES["muse"]["arch"], "muse-glimmer")

    def test_the_family_has_no_vision_and_no_draft_layer_yet(self):
        fam = setup.OWN_PATH_FAMILIES["muse"]
        self.assertNotIn("vision", fam)
        self.assertNotIn("mmproj", fam)
        self.assertEqual(fam["mtp"], 0)


class RunConfig(unittest.TestCase):
    def test_a_run_config_named_for_a_muse_size_is_read_back_as_that_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            for q in SIZES:
                cfg = Path(tmp) / f"strata-muse-glimmer-1.5-30b-{q.lower()}.json"
                cfg.write_text(json.dumps({"arch": "muse-glimmer", "args": ["--max-context", "65536"],
                                           "model_name": f"muse-glimmer-1.5-30b-{q.lower()}"}), encoding="utf-8")
                got = setup.choices_from_config(cfg)
                self.assertEqual((got["family"], got["model"], got["context"]), ("muse", q, 65536), q)


class ServerIds(unittest.TestCase):
    def test_the_server_knows_muse_ids_as_strata_ids(self):
        from serve.server import Service
        self.assertTrue(Service.is_strata_model_id("muse-glimmer-1.5-30b-int4-q4_k"))
        self.assertTrue(Service._FAMILY_PREFIX.match("muse-glimmer-1.5-30b-int4-q4_k"))
        self.assertFalse(Service._FAMILY_PREFIX.match("muse-glimmer-1x5-30b-int4-q4_k"))


if __name__ == "__main__":
    unittest.main()
