"""七档方向保护、实际存储及配对输入的工程反例。"""

import math
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_missing_manifests import MaskFixture
from utils.io import read, save


class Directions(unittest.TestCase):
    def test_t14_t16_all_amplitudes_for_either_group_and_local_retries(self):
        from utils.experiment.inputs.directions import propose

        for group in ("weighted", "uniform"):
            for left in (1, 31, 32):
                calls = []

                def angles(key, point, attempt):
                    calls.append((key["purpose"], point, attempt))
                    return math.pi if attempt <= left else 0.0

                row = propose(
                    (5.5, 0), 10, [1, 2, 3], {"purpose": group + "-directions"}, angles
                )
                self.assertEqual(
                    [k[2] for k in calls], list(range(1, min(left + 1, 32) + 1))
                )
                self.assertTrue(
                    all(
                        k[0] == group + "-directions" and k[1] == [1, 2, 3]
                        for k in calls
                    )
                )
                self.assertEqual(row["attempts"][0]["rejected"], [0.5])
                self.assertEqual(row["retries"], min(left, 31))
                if left < 32:
                    self.assertEqual(row["state"], "accepted")
                    self.assertEqual(row["unit"], [1.0, 0.0])
                    self.assertEqual(row["landings"][-1], [25.5, 0.0])
                else:
                    self.assertEqual(row["state"], "attempts_exhausted")
                    self.assertNotIn("unit", row)
        for bad in (math.nan, math.inf):
            row = propose((1.0, 0.0), 10, [0, 0, 5], {}, lambda *args: bad)
            self.assertEqual((row["state"], len(row["attempts"])), ("invalid", 1))

    def test_t15_stored_boundary_and_precision(self):
        from utils.experiment.inputs.directions import (
            protected,
            verify_landing,
            landing,
        )

        points = [(0, 0), (0.6, 0.6), (0.8, 0.8), (1, 0), (0, -1), (-3, 150)]
        self.assertEqual(
            [protected(p) for p in points], [True, True, False, False, False, False]
        )
        u = (1.0, 0.0)
        short = landing((-4.04, 0.28), 10, 0.5, u)
        self.assertEqual(math.hypot(*short), 1.0)
        self.assertTrue(protected(short))
        xy = (-4.72, 0.96)
        good = np.asarray(landing(xy, 10, 0.5, u))
        self.assertFalse(protected(good))
        verify_landing(xy, 10, 0.5, 0.0, u, good)
        single = good.astype(np.float32)
        self.assertTrue(protected(single))
        with self.assertRaisesRegex(ValueError, "guard"):
            verify_landing(xy, 10, 0.5, 0.0, u, single)
        original = (0.1, 0.1)
        rounded = np.asarray(landing(original, 10, 2, u), dtype=np.float32)
        verify_landing(original, 10, 2, 0.0, u, rounded)
        with self.assertRaisesRegex(ValueError, "direction"):
            verify_landing(original, 10, 2, 0.0, (-1.0, 0.0), np.array([-19.9, 0.1]))
        with self.assertRaisesRegex(ValueError, "unchanged"):
            verify_landing((1.0e22, 1), 10, 2, 0.0, u, np.array([1.0e22, 1]))


class OffsetInputs(MaskFixture):
    def setUp(self):
        super().setUp()
        self.xy[:, 1:] = 0
        self.xy[:, 0] = [10, 20]
        self.xy[:, 0, 11:13, 1] = 30
        self.xy[7, 0, 6] = 0
        self.register()
        self.weights = self.base / "weights.json"
        save(self.weights, dict(version="verify", weights=[1 / 17] * 17))

    def batch(self, *conditions, folder="shared", **kw):
        self.options["artifacts"] = str(self.base / folder)
        return self.prepare(
            *conditions, stage="--offset-inputs", fixture_weights="weights.json", **kw
        )

    def test_cold_starts_t01_t20_and_zero_leakage(self):
        all_rows = self.batch(*(f"C{i}" for i in range(3, 14)))
        self.assertEqual(len(all_rows["inputs"]), 33)
        self.assertEqual(len(all_rows["directions"]), 6)
        self.assertEqual(len(all_rows["pairs"]), 3)
        self.assertTrue(all(r["state"] == "passed" for r in all_rows["pairs"]))
        masks = self.prepare("C1", "C2", operation="resume")
        for i in range(1, 4):
            items = {r["condition"]: r for r in all_rows["inputs"] if r["draw"] == i}
            screening = {
                x["condition"]: x["miss_id"] for x in masks["inputs"] if x["draw"] == i
            }
            self.assertEqual(
                items["C4"]["screening"], [screening["C1"], screening["C2"]]
            )
            self.assertNotEqual(
                items["C4"]["direction_id"], items["C13"]["direction_id"]
            )
            xy = {}
            for c, r in items.items():
                with (
                    np.load(self.base / "shared" / r["observable"]) as obs,
                    np.load(self.base / "shared" / r["evaluation_only"]) as truth,
                ):
                    self.assertEqual(
                        set(obs.files),
                        {
                            "xy",
                            "persons",
                            "frames",
                            "anchor",
                            "ball",
                            "observed",
                            "occupied",
                        },
                    )
                    self.assertEqual(obs["xy"].dtype, np.float64)
                    np.testing.assert_array_equal(truth["reference"], self.xy)
                    np.testing.assert_array_equal(
                        obs["observed"], self.xy.any(-1) & ~truth["missing"]
                    )
                    self.assertFalse(np.any(truth["missing"] & truth["offset"]))
                    self.assertEqual(truth["offset"].sum(), 14)
                    np.testing.assert_array_equal(obs["ball"], np.full((20, 2), 7))
                    xy[c] = obs["xy"]
                    if c != "C13":
                        self.assertEqual(r["direction_id"], items["C4"]["direction_id"])
                    expected = self.xy + truth["direction"] * float(
                        r["multiplier"] * 10
                    )
                    expected[truth["missing"]] = 0
                    np.testing.assert_array_equal(xy[c], expected)
            for c, parent, mask in [
                ("C5", "C4", "C1"),
                ("C6", "C4", "C2"),
                ("C7", "C3", "C1"),
            ]:
                expected = xy[parent].copy()
                with np.load(
                    self.base
                    / "shared"
                    / next(
                        x["evaluation_only"]
                        for x in masks["inputs"]
                        if x["draw"] == i and x["condition"] == mask
                    )
                ) as f:
                    expected[f["missing"]] = 0
                np.testing.assert_array_equal(xy[c], expected)
        for conditions in [("C4",), ("C6", "C4", "C5"), ("C7",), ("C13",)]:
            if conditions == ("C13",):
                self.weights.unlink()
            single = self.batch(*conditions, folder="-".join(conditions))
            self.assertEqual(
                single["inputs"],
                [r for r in all_rows["inputs"] if r["condition"] in conditions],
            )
            if conditions == ("C13",):
                self.assertNotIn("weight", str(single))
                self.assertEqual(
                    single, self.batch("C13", folder="C13", operation="resume")
                )

    def test_t02_t16_only_current_position_retries_or_blocks(self):
        self.xy[:, 0] = [5.5, 0.0]
        self.xy[:, 0, 11:13, 1] = 10.0
        self.register((100, 200))

        def run(name, rejected):
            def angle(key, point, attempt):
                if (key["anchor"], key["draw"], key["group"], point) == (
                    100,
                    1,
                    "weighted",
                    target,
                ) and attempt <= rejected:
                    return math.pi
                return 0.0

            with patch("utils.experiment.inputs.direction_records.random_angle", angle):
                return self.batch("C4", "C13", folder=name, failed=(rejected == 32))

        target = None
        direct = run("direct", 0)

        def pop_target(rows):
            return rows.pop(
                next(
                    i
                    for i, r in enumerate(rows)
                    if (r["anchor"], r["draw"], r["group"]) == (100, 1, "weighted")
                )
            )

        first = pop_target(direct["directions"])
        target = next(
            p["point"] for p in first["points"] if p["point"][1] not in (11, 12)
        )
        for n in (31, 32):
            batch = run(f"reject{n}", n)
            changed = pop_target(batch["directions"])
            self.assertEqual(batch["directions"], direct["directions"])
            self.assertEqual(batch["selections"], direct["selections"])
            for point, ref in zip(changed["points"], first["points"], strict=True):
                if point["point"] != target:
                    self.assertEqual(point, ref)
                else:
                    self.assertEqual(point["attempt_count"], 32)
                    self.assertEqual(point["retries"], 31)
                    self.assertEqual(
                        point["state"], "accepted" if n == 31 else "attempts_exhausted"
                    )
            blocked = [r for r in batch["inputs"] if r["state"] == "blocked"]
            self.assertEqual(len(blocked), int(n == 32))
            if blocked:
                self.assertNotIn("input_id", blocked[0])
                self.assertEqual(sum(r["state"] == "passed" for r in batch["pairs"]), 5)

    def test_damaged_direction_or_cache_cannot_be_rebound(self):
        for role in ("bindings", "records", "observable", "evaluation_only"):
            original = self.batch("C13", folder=role)
            root = self.base / role
            path = (
                next((root / "Verify/directions" / role).glob("*.json"))
                if role in ("bindings", "records")
                else root / original["inputs"][0][role]
            )
            path.write_bytes(b"null")
            for op in ("resume", "regenerate"):
                with self.subTest(role=role, operation=op):
                    failed = self.batch("C13", operation=op, folder=role, failed=True)
                    self.assertEqual(path.read_bytes(), b"null")
                    self.assertEqual(len(failed["failures"]), 1)
                    self.assertEqual(
                        sum(r["state"] == "verified" for r in failed["inputs"]), 2
                    )

    def test_t19_t20_detect_each_wrong_point(self):
        from utils.experiment.inputs.paired_checks import check_stored, check_selection
        from types import SimpleNamespace
        from utils.experiment.inputs.population import population
        from utils.readers.anatomy import COCO

        report = self.batch("C5")
        row = report["inputs"][0]
        proposal = report["directions"][0]
        positions = report["selections"][0]
        with np.load(self.base / "shared" / row["observable"]) as f:
            obs = dict(f)
        with np.load(self.base / "shared" / row["evaluation_only"]) as f:
            truth = dict(f)
        clip = SimpleNamespace(
            name="1-100",
            xy=self.xy,
            observed=self.xy.any(-1),
            joint_types=None,
            **{k: obs[k] for k in ("frames", "persons", "occupied", "anchor", "ball")},
        )
        masks = []
        for key in row["screening"]:
            doc = read(self.base / "shared/Verify/missing/manifests" / (key + ".json"))
            mask = np.zeros_like(clip.observed)
            for m, j, t in doc["added"]:
                mask[t, m, j] = True
            masks.append(mask)
        check_stored(clip, masks, "C5", proposal, 2.0, obs, truth)
        for issue in (
            "native",
            "overlap",
            "unchanged",
            "union",
            "wrong_vector",
            "ball",
        ):
            actual = {k: a.copy() for k, a in obs.items()}
            labels = {k: a.copy() for k, a in truth.items()}
            if issue == "native":
                labels["missing"][7, 0, 6] = True
            if issue == "overlap":
                labels["missing"] |= labels["offset"]
            if issue == "unchanged":
                actual["xy"][labels["offset"]] = self.xy[labels["offset"]]
            if issue == "union":
                labels["missing"] |= masks[1]
                self.assertTrue((masks[1] & ~masks[0]).any())
                actual["observed"][masks[1]] = False
                actual["xy"][masks[1]] = 0
            if issue == "wrong_vector":
                labels["direction"] *= -1
            if issue == "ball":
                actual["ball"][0, 0] += 1
            with (
                self.subTest(issue=issue),
                self.assertRaisesRegex(ValueError, "at .*expected .*got"),
            ):
                check_stored(clip, masks, "C5", proposal, 2.0, actual, labels)
        pop = population(self.xy, clip.observed, COCO)
        old = tuple(np.argwhere(masks[0] & ~masks[1] & pop["E"])[0])
        new = tuple(np.argwhere(~masks[0] & ~masks[1] & pop["E"])[0])
        masks[0][old] = False
        masks[0][new] = True
        with self.assertRaisesRegex(ValueError, "at .*expected .*got"):
            check_selection(clip, pop, positions, masks)

    def test_parallel_regeneration_resume_and_different_clip_batches(self):
        from concurrent.futures import ThreadPoolExecutor
        import subprocess
        import sys
        import yaml
        from tests.test_missing_manifests import ROOT

        def execute(tag, conditions, op):
            cfg = self.base / (tag + ".yaml")
            cfg.write_text(
                yaml.safe_dump(
                    dict(
                        schema="atsr.experiment.v2",
                        project_root=str(ROOT),
                        dataset=str(ROOT / "config/datasets/volleyball_group.yaml"),
                        p0=dict(
                            self.options,
                            conditions=conditions,
                            operation=op,
                            fixture_weights="weights.json",
                        ),
                    )
                )
            )
            cmd = [
                sys.executable,
                "-m",
                "utils.experiment.inputs.build",
                "--experiment",
                str(cfg),
                "--offset-inputs",
            ]
            receipt = read(subprocess.check_output(cmd, cwd=ROOT, text=True).strip())
            return read(receipt["artifact"]), receipt["generation"]

        self.register((200, 100))
        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(execute, "first", ["C4", "C5", "C13"], "regenerate")
            b = pool.submit(execute, "second", ["C13", "C5", "C4"], "regenerate")
            full = a.result()[0]
            self.assertEqual(full, b.result()[0])
        self.register((100,))
        half, counts = execute("half", ["C4", "C13"], "resume")
        self.assertEqual(counts["directions_reused"], 6)
        self.assertEqual(counts["directions_generated"], 0)
        self.assertEqual(
            half["inputs"],
            [
                r
                for r in full["inputs"]
                if r["anchor"] == 100 and r["condition"] != "C5"
            ],
        )
        self.register((100, 200))
        save(self.weights, dict(version="updated", weights=[0] + [1 / 16] * 16))
        changed, counts = execute("both", ["C5", "C13", "C4"], "resume")
        self.assertEqual(
            (counts["directions_reused"], counts["directions_generated"]), (6, 6)
        )
        self.assertEqual(
            [r for r in full["inputs"] if r["condition"] == "C13"],
            [r for r in changed["inputs"] if r["condition"] == "C13"],
        )

    def test_zero_plan_preserves_condition_and_raw_status(self):
        self.xy[:] = 0
        self.register()
        data = self.batch("C4", "C5", "C6", "C13")
        self.assertEqual(len(data["inputs"]), 12)
        self.assertEqual(len({i["input_id"] for i in data["inputs"]}), 12)
        self.assertEqual(len({i["observable_id"] for i in data["inputs"]}), 1)
        self.assertTrue(
            all(d["attempts"] == d["retries"] == 0 for d in data["directions"])
        )
        self.options.pop("observations")
        with self.assertRaises(SystemExit):
            self.batch("C13")
