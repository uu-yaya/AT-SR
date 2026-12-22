"""P6 V01–V02。以正文给出的条件独立构造期望键。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from utils.io import sha, save, read
from utils.experiment import recognition_contract as rc
from utils.experiment.inputs.recognition_plan import prepare
from utils.experiment.predict import recognition_probe as probe


class Plans(unittest.TestCase):
    def test_union(self):
        expected = set()
        matrix = {
            "Clean-Ref": [0],
            "Unrepaired": [1, 2, 3, 4, 5, 6, 7, 13],
            "AT-SR": [0, 1, 2, 3, 4, 5, 6, 7, 13, 14],
            "Mask-Only": [1, 2],
            "Miss-Only": [5, 6, 7],
            "Naive-Rep": [0, 5, 6],
            "w/o ITRC": [5, 6],
            "w/o SCG": [4, 5, 6],
            "w/o OFMR": [5, 6],
            "w/o RMFM": [14],
        }
        for method, conditions in matrix.items():
            for c in conditions:
                draws: list[int | None] = [1, 2, 3] if c else [None]
                for d in draws:
                    expected.add((method, f"C{c}", d))
        all_rows = rc.expand(["4.4", "4.5"])
        self.assertEqual(
            expected,
            {(r["method"], r["condition"], r["draw"]) for r in all_rows.values()},
        )
        self.assertEqual(list(all_rows), list(rc.expand(["4.5", "4.4", "4.4"])))
        self.assertEqual(len(rc.roster()), 1337)
        self.assertEqual(len(set(rc.roster())), 1337)
        for query, size in (
            ("4.4", 72),
            ("4.5", 43),
            ("62", 36),
            ("all", 99),
            ("intervals", 48),
            ("18b", 19),
            ("59a/C0", 2),
            ("59b/C6/Naive-Rep", 6),
            ("62/C5/ITRC", 6),
        ):
            self.assertEqual(len(rc.expand([query])), size, query)
        for row in all_rows.values():
            if row["condition"] == "C0":
                self.assertIsNone(row["draw"])
                self.assertIsNone(row["seed"])
        with self.assertRaises(ValueError):
            rc.expand(["62/C1/RMFM"])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def next(self, name, query, previous=None, **kwargs):
        out = self.root / name
        out.mkdir()
        p = prepare(out=out, request=[query], **(previous or {}))
        return probe.run(
            Path(p["plan"]), plan_sha256=p["plan_sha256"], out=out, **kwargs
        )

    def test_only_boolean_false(self):
        path = self.root / "index.json"
        save(path, dict(contract={**rc.contract(), "formal_eligible": 0}, entries={}))
        with self.assertRaises(ValueError):
            rc.index(path, sha(path))

    def test_hit_missing_damage_and_repair(self):
        x = self.next("first", "59a/C0")
        prior = dict(previous=Path(x["index"]), previous_sha256=x["index_sha256"])
        self.assertEqual(x["forward_members"], 2674)
        with patch.object(probe, "forward", side_effect=AssertionError):
            self.assertEqual(self.next("copy", "59a/C0", prior)["forward_calls"], 0)
        self.assertEqual(
            self.next("inspect", "59a/C0", prior, recheck=True)["counts"]["rechecked"],
            2,
        )
        index = read(prior["previous"])
        first = next(iter(index["entries"].values()))
        path = Path(first["path"])
        before = path.read_bytes()
        path.unlink()
        with self.assertRaises(ValueError):
            self.next("missing", "59a/C0", prior)
        rebuilt = self.next("repair", "59a/C0", prior, rebuild=True)
        self.assertEqual(rebuilt["counts"]["rebuilt"], 1)
        self.assertFalse(path.exists())
        path.write_bytes(before)
        for name in ("duplicate", "order", "wrong_draw", "drop", "extra", "scores"):
            piece = json.loads(before)
            rows = piece["rows"]
            if name == "duplicate":
                rows[3] = rows[2]
            if name == "order":
                rows[2], rows[3] = rows[3], rows[2]
            if name == "wrong_draw":
                piece["identity"]["draw"] = 1
            if name == "drop":
                rows.pop()
            if name == "extra":
                rows[0]["label"] = 0
            if name == "scores":
                rows[0]["prediction"] = 9
            save(path, piece)
            first["sha256"] = sha(path)
            save(prior["previous"], index)
            with self.assertRaises(ValueError, msg=name):
                self.next(
                    name,
                    "59a/C0",
                    dict(
                        previous=prior["previous"],
                        previous_sha256=sha(prior["previous"]),
                    ),
                )
        path.write_bytes(before)
        first["sha256"] = sha(path)
        save(prior["previous"], index)
        self.assertEqual(self.next("restore", "59a/C0", prior)["forward_calls"], 0)

    def test_empty_and_repeated_requests(self):
        with self.assertRaises(ValueError):
            prepare(out=self.root, request=[])
        initial = self.next("first", "AT-SR:C5")
        prior = dict(
            previous=Path(initial["index"]), previous_sha256=initial["index_sha256"]
        )
        first = read(prior["previous"])["entries"]["AT-SR:C5:2"]
        Path(first["path"]).unlink()
        plan = prepare(out=self.root, request=["AT-SR:C5"] * 2, **prior)
        self.assertEqual(plan["affected"], {"AT-SR:C5:2": ["AT-SR:C5"]})
        result = probe.run(
            Path(plan["plan"]),
            out=self.root,
            plan_sha256=plan["plan_sha256"],
            rebuild=True,
        )
        self.assertEqual(result["counts"]["rebuilt"], 1)

    def test_cross_draw_and_component_changes(self):
        initial = self.next("first", "AT-SR:C5")
        path = Path(initial["index"])
        doc = read(path)
        first = doc["entries"]["AT-SR:C5:1"]
        target = Path(first["path"])
        source = target.read_bytes()
        for action in ("other draw", "not max", "swap"):
            record = json.loads(source)
            a, b = record["rows"][:2]
            if action == "other draw":
                record["rows"] = read(doc["entries"]["AT-SR:C5:2"]["path"])["rows"]
            elif action == "not max":
                a["scores"][(a["prediction"] + 1) % 8] -= 0.5
            else:
                for key in ("scores", "prediction"):
                    a[key], b[key] = b[key], a[key]
            save(target, record)
            first["sha256"] = sha(target)
            save(path, doc)
            with patch.object(probe, "forward", side_effect=AssertionError):
                plan = prepare(
                    out=self.root,
                    request=["AT-SR:C5"],
                    previous=path,
                    previous_sha256=sha(path),
                )
            self.assertEqual(list(plan["blocked"]), ["AT-SR:C5:1"], action)
            self.assertEqual(len(plan["reusable"]), 2)
