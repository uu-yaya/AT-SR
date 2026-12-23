"""仅用内置人工窗口交叉核对分轮汇总，禁止访问任何正式材料。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from collections import defaultdict

from utils.readers.anatomy import torso_scales, COCO
from utils.io import sha
from utils.experiment import formal_sor as stage, formal_sor_tables as tables
from utils.experiment import preflight_pad as pad, preflight_sor as sr


class SOR(TestCase):
    def test_integrity(self):
        import numpy as np

        row = dict(
            name="dummy", x=np.arange(20 * 12 * 17 * 2, dtype=float).reshape(stage.BASE)
        )
        row["x"][0] = np.nan
        row["more"] = np.stack([row["x"], -row["x"]])
        row["empty"] = np.empty((0, 2))
        row["label"] = np.array("full")
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "dummy.bin"
            w = stage.Writer(path)
            w.add(row)
            ref = w.seal()
            [loaded] = list(stage.rows(path, ref, 1))
            self.assertEqual(pad._pin(row), pad._pin(loaded))
            path.write_bytes(path.read_bytes() + b"!")
            self.assertNotEqual(ref["sha256"], sha(path))
            with self.assertRaises(ValueError):
                list(stage.rows(path, ref, 1))

    def test_formal_rollups_against_fixture(self):
        fit, key = pad.fit.seal_calibration(pad.synthetic_view("calibrate", "train"))
        public, private, anchor = pad.prepare_pad("test", sample_size=2)
        source, pin = pad.seal_pad(public, anchor, fit, key)
        seal, ref = sr.seal_sor(source, pin)
        expected = sr.score_sor(seal, ref, source, pin, lambda: private)["tables"]
        registry = {
            r["token"]: (r["B"], info, t)
            for r, info, t in zip(
                source["rows"],
                private["manifest"]["rows"],
                private["evaluation"],
                strict=True,
            )
        }
        rolls = defaultdict(list)
        controls = {"limb": [], "retain": []}
        with TemporaryDirectory() as dest:
            for g in seal["groups"]:
                rows = []
                full_changes = modified = 0
                for pos, source_row in enumerate(g["rows"]):
                    row = stage.unpack(stage.pack(source_row))
                    self.assertEqual(pad._pin(source_row), pad._pin(row))
                    z, src, t = registry[row["token"]]
                    stage.check(z, row)
                    scales, _ = torso_scales(
                        t["reference"], t["reference_observed"], COCO
                    )
                    info = {
                        k: src[k]
                        for k in (
                            "token",
                            "video",
                            "anchor",
                            "condition",
                            "draw",
                            "seed",
                        )
                    }
                    info.update(
                        position=pos,
                        group=g["meta"]["group"],
                        pad_sha256=row["pad_sha256"],
                    )
                    rows.append((info, z, t, scales, row))
                    full_changes += int(row["writeback"]["changed"].sum())
                    modified += int(row["topk"]["changed"].sum())
                budget = g["budget"]
                item = dict(
                    meta=g["meta"],
                    group=g["meta"]["group"],
                    budget=dict(
                        **budget,
                        full_changes=full_changes,
                        modified=modified,
                        accepted=budget["K"] + budget["M"],
                    ),
                )
                with patch.object(tables, "joined", return_value=iter(rows)):
                    result, _ = tables.round_data(
                        None, (None, item, info["seed"]), Path(dest), controls
                    )
                for k, v in result.items():
                    rolls[k].append(v)
            actual = tables.combine(
                rolls,
                controls,
                {
                    "D6": {
                        "priority": ["C5", "C3", "C4", "C6", "C7"],
                        "cases": ["beneficial", "harmful"],
                    },
                    "delta": 0.18359375,
                },
            )
            for method, fields in {
                "2.1": ["hypotheses"],
                "2.2A": ["D7"],
                "2.2B": ["D8"],
                "2.3A1": ["D9"],
                "2.3B": ["D10a", "D10b", "H7a"],
                "2.3C": ["D10c", "D10d", "D10e", "H7b"],
            }.items():
                for field in fields:
                    self.assertEqual(
                        expected[method][field], actual[method][field], field
                    )
