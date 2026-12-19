"""P0-03 独立夹具。所有种子只用于合成验收。"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import yaml

from utils.experiment.inputs.build import main
from utils.io import read, save, sha

ROOT = Path(__file__).resolve().parents[1]


class MaskFixture(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.options: dict = dict(
            mode="Verify",
            splits=["validation"],
            observations="sources.json",
            protocol="protocol.json",
            artifacts=str(self.base / "shared"),
        )
        self.seeds = dict(
            version="sample-v1",
            generator="PCG64",
            numpy="1.26.4",
            derivation="sha256-le32-v1",
            seeds=[36, 4, 5],
        )
        save(self.base / "protocol.json", self.seeds)
        self.xy = np.ones((20, 12, 17, 2), np.float64)
        self.register()

    def register(self, anchors=(100,)):
        entries = []
        for a in anchors:
            path = self.base / f"{a}.npz"
            valid = (self.xy != 0).any(-1)
            np.savez(
                path,
                xy=self.xy,
                observed=valid,
                occupied=valid.any(axis=(0, 2)),
                frames=np.arange(a - 10, a + 10),
                persons=np.arange(12),
                ball=np.full((20, 2), 7),
            )
            entries.append(dict(video=1, anchor=a, file=path.name, sha256=sha(path)))
        save(self.base / "sources.json", dict(version="toy-v1", roster=dict(validation=entries)))

    def prepare(self, *conditions, tag="trial", stage="--missing-manifests", failed=False, **options):
        config = self.base / (tag + ".yaml")
        config.write_text(
            yaml.safe_dump(
                dict(
                    schema="atsr.experiment.v2",
                    project_root=str(ROOT),
                    dataset=str(ROOT / "config/datasets/volleyball_group.yaml"),
                    p0=dict(self.options, conditions=list(conditions), **options),
                )
            )
        )
        with redirect_stdout(StringIO()) as out:
            args = ["--experiment", str(config), stage]
            if failed:
                with self.assertRaises(SystemExit) as exc:
                    main(args)
                self.assertEqual(exc.exception.code,2)
            else:
                main(args)
        ref = read(out.getvalue().strip())
        self.assertEqual(ref["sha256"], sha(ref["artifact"]))
        return read(ref["artifact"])


class MissingManifests(MaskFixture):
    def test_c0_once_rand_three_rounds_with_independent_point_oracle(self):
        result = self.prepare("C0", "C1")
        self.assertFalse(result["formal"])
        self.assertTrue(result["synthetic"])
        self.assertEqual(len(result["inputs"]), 4)
        (c0,) = [i for i in result["inputs"] if i["condition"] == "C0"]
        self.assertIsNone(c0["draw"])
        self.assertIsNone(c0["seed"])
        self.assertEqual([i["draw"] for i in result["inputs"] if i["condition"] == "C1"], [1, 2, 3])
        (rand,) = [m for m in result["manifests"] if m["draw"] == 3]
        self.assertEqual(len(rand["added"]), 401)
        self.assertEqual(rand["added"][:3], [[0, 1, 4], [0, 3, 4], [0, 3, 16]])
        self.assertEqual(rand["seed"], 5)
        with np.load(self.base / "shared" / result["inputs"][-1]["observable"]) as obs:
            np.testing.assert_array_equal(obs["xy"][4, 0, 1], [0, 0])
            self.assertFalse(obs["observed"][4, 0, 1])
            self.assertFalse(set(obs.files) & {"reference", "missing", "seed", "added"})
            self.assertTrue((obs["ball"] == 7).all())

    def test_t04_full_slots_include_last_frame_in_both_windows(self):
        r = self.prepare("C2", "C15")
        self.assertEqual(len(r["manifests"]), 6)
        for purpose, length, last_start in [("Part-5f", 5, 15), ("Part-10f", 10, 10)]:
            (item,) = [m for m in r["manifests"] if m["purpose"] == purpose and m["draw"] == 3]
            regions = item["regions"]
            self.assertEqual(len({(c["slot"], c["part"]) for c in regions}), 12)
            self.assertEqual(max(c["start"] for c in regions), last_start)
            self.assertTrue(all(c["length"] == length for c in regions))
            self.assertIn(19, {t for _, _, t in item["added"]})
            if length == 5:
                self.assertEqual(sum(c["part"] == "head" for c in regions), 2)
                self.assertEqual(len(item["added"]), 200)
                self.assertLess(len({c["slot"] for c in regions}), 12)
                (row,) = [row for row in r["totals"] if row["purpose"] == purpose and row["draw"] == 3]
                self.assertEqual((row["eligible"], row["observations"], row["added"]), (60, 4080, 200))
                self.assertAlmostEqual(row["rate"], 200 / 4080)
                self.assertEqual(row["selected_rate"], 0.2)
                self.assertEqual(row["person_frames"], len({(m, t) for m, _, t in item["added"]}))

    def test_t05_zero_additions_distinguish_left_right_and_preserve_empty_clip(self):
        self.xy[:, 1:] = 0
        self.xy[:5, 0, 5:11] = 0
        self.register()
        r = self.prepare("C2")
        left, right, _ = r["manifests"]
        for item, part in [(left, "left_arm"), (right, "right_arm")]:
            self.assertEqual(item["observations"], 310)
            self.assertEqual(item["added"], [])
            self.assertEqual(item["regions"], [dict(slot=0, part=part, start=0, length=5, added=0)])
        self.assertNotEqual(left["miss_id"], right["miss_id"])
        self.assertEqual(r["inputs"][0]["observable_id"], r["inputs"][1]["observable_id"])
        self.assertEqual([i["zero"] for i in r["totals"][:2]], [1, 1])
        self.xy[:] = 0
        self.register()
        empty = self.prepare("C1", "C2", "C15")
        self.assertEqual(len(empty["inputs"]), 9)
        for item in empty["manifests"]:
            self.assertTrue(item["skipped"])
            self.assertEqual(item["added"], [])
            self.assertEqual(item["regions"], [])
        self.assertIsNone(empty["totals"][0]["rate"])

    def test_t01_screening_is_not_application_and_masks_are_counted_once(self):
        c4 = self.prepare("C4")
        c13 = self.prepare("C13")
        together = self.prepare("C7", "C6", "C1", "C5", "C2", "C4", "C3")
        self.assertEqual(c4["manifests"], c13["manifests"])
        self.assertEqual(c4["manifests"], together["manifests"])
        self.assertEqual(c4["totals"], together["totals"])
        self.assertEqual(len(c4["manifests"]), 6)
        for draw in range(1, 4):
            group = {i["condition"]: i for i in together["inputs"] if i["draw"] == draw}
            self.assertEqual(group["C1"]["miss_id"], group["C5"]["miss_id"])
            self.assertEqual(group["C1"]["miss_id"], group["C7"]["miss_id"])
            self.assertEqual(group["C2"]["miss_id"], group["C6"]["miss_id"])
            self.assertIsNone(group["C4"]["miss_id"])
            self.assertNotIn("observable", group["C4"])
            for i in ["C3", "C4", "C5", "C6", "C7"]:
                self.assertEqual(group[i]["state"], "awaiting_offset")
                self.assertEqual(group[i]["screening"], [group["C1"]["miss_id"], group["C2"]["miss_id"]])
            self.assertEqual(len({i["input_id"] for i in group.values()}), 7)

    def test_t02_real_processes_reordered_subsets_and_recovery(self):
        from concurrent.futures import ThreadPoolExecutor
        import subprocess
        import sys

        def run(tag, conditions, op):
            cfg = self.base / (tag + ".yaml")
            cfg.write_text(
                yaml.safe_dump(
                    dict(
                        schema="atsr.experiment.v2",
                        project_root=str(ROOT),
                        dataset=str(ROOT / "config/datasets/volleyball_group.yaml"),
                        p0=dict(self.options, conditions=conditions, operation=op),
                    )
                )
            )
            p = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "utils.experiment.inputs.build",
                    "--experiment",
                    str(cfg),
                    "--missing-manifests",
                ],
                check=True,
                capture_output=True,
                text=True,
                cwd=ROOT,
            )
            receipt = read(p.stdout.strip())
            return read(receipt["artifact"]), receipt["generation"]

        self.register([200, 100])
        with ThreadPoolExecutor(2) as pool:
            a, b = pool.map(
                lambda args: run(*args),
                [("a", ["C4", "C2", "C1"], "regenerate"), ("b", ["C1", "C4", "C2"], "regenerate")],
            )
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], dict(generated=12, reused=0))
        self.register([100])
        partial, counts = run("subset", ["C1", "C2"], "resume")
        self.assertEqual(counts, dict(generated=0, reused=6))
        self.assertEqual(partial["manifests"], [m for m in a[0]["manifests"] if m["anchor"] == 100])
        self.register([100, 200])
        after, resumed = run("restored", ["C4", "C1", "C2"], "resume")
        self.assertEqual(after, a[0])
        self.assertEqual(resumed, dict(generated=0, reused=12))
        self.register([200])
        cold = self.prepare("C1", "C2", artifacts=str(self.base / "independent"))
        self.assertEqual(cold["manifests"], [m for m in a[0]["manifests"] if m["anchor"] == 200])

    def test_eight_stream_domains_attempts_and_positions_are_isolated(self):
        from utils.experiment.inputs.streams import RESEARCH_PURPOSES, research_stream

        key = dict(protocol="sample-v1", data="toy-v1", split="validation", video=1, anchor=100, draw=1)
        streams = [
            research_stream(36, dict(key, purpose=p), attempt=a, position=pos).bytes(16)
            for p in RESEARCH_PURPOSES
            for a in (1, 2)
            for pos in ([1, 2, 3], [2, 2, 3])
        ]
        self.assertEqual(len(set(streams)), 32)
        with self.assertRaises(ValueError):
            research_stream(36, dict(key, purpose="weighted-directions"))

    def test_protocol_and_source_conflicts_stop_before_reuse(self):
        from contextlib import redirect_stderr

        with redirect_stderr(StringIO()):
            for override in ({"seeds": [1, 1, 3]}, {"numpy": "0.1"}, {"percent": 99}):
                save(self.base / "protocol.json", {**self.seeds, **override})
                with self.subTest(override=override), self.assertRaises(SystemExit):
                    self.prepare("C1")
            save(self.base / "protocol.json", self.seeds)
            for opts in (dict(mode="Formal"), dict(unknown=True), dict(fixture="also.json")):
                with self.subTest(opts=opts), self.assertRaises(SystemExit):
                    self.prepare("C1", **opts)
            self.prepare("C1")
            save(self.base / "protocol.json", {**self.seeds, "seeds": [1, 2, 3]})
            with self.assertRaises(SystemExit):
                self.prepare("C1")
            save(self.base / "protocol.json", self.seeds)
            (self.base / "100.npz").write_bytes(b"altered")
            with self.assertRaises(SystemExit):
                self.prepare("C1", operation="resume")

    def test_damaged_zero_addition_region_cannot_be_accepted_from_identical_array(self):
        from contextlib import redirect_stderr

        self.xy[:, 1:] = 0
        self.xy[:5, 0, 5:11] = 0
        self.register()
        item = self.prepare("C2")["manifests"][0]
        path = self.base / "shared" / "Verify" / "missing" / "manifests" / (item["miss_id"] + ".json")
        item["regions"][0]["part"] = "right_arm"
        save(path, item)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.prepare("C2", operation="resume")

    def test_last_original_observation_may_be_lost_without_reassigning_slot(self):
        self.xy[:] = 0
        self.xy[1, 0, 5] = [1, 2]
        self.register()
        result = self.prepare("C2")
        self.assertEqual(result["manifests"][0]["added"], [[0, 5, 1]])
        with np.load(self.base / "shared" / result["inputs"][0]["observable"]) as obs:
            self.assertFalse(obs["observed"].any())
            self.assertEqual(np.flatnonzero(obs["occupied"]).tolist(), [0])

    def test_raw_source_reverified_before_resuming_masks(self):
        import pickle
        from contextlib import redirect_stderr

        self.options.pop("observations")
        self.options["fixture"] = "raw.json"
        raw = self.base / "raw"
        pose = np.zeros((20, 12, 17, 3))
        pose[..., 2] = np.arange(17)
        pose[:, 7, :, :2] = self.xy[:, 7]
        for name, data in [
            ("joints/1/100.pickle", pickle.dumps(dict(enumerate(pose, 90)))),
            ("volleyball_ball_annotation/1/100.txt", b"2 3\n" * 41),
            ("videos/1/annotations.txt", b"100.jpg r_set\n"),
        ]:
            path = raw / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        save(
            self.base / "raw.json",
            dict(
                raw_root="raw",
                reader="volleyball-raw-v1",
                version="raw-toy",
                roster={"validation": ["1-100"]},
                hashes={str(p.relative_to(raw)): sha(p) for p in raw.rglob("*") if p.is_file()},
            ),
        )
        self.assertEqual(self.prepare("C1")["manifests"][0]["slots"], [7])
        (raw / "volleyball_ball_annotation/1/100.txt").unlink()
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.prepare("C1", operation="resume")

    def test_one_original_per_clip_even_with_all_mask_consumers(self):
        result = self.prepare("C0", "C1", "C2", *(f"C{i}" for i in range(3, 14)))
        self.assertEqual(len(result["inputs"]), 40)
        self.assertEqual(len(result["manifests"]), 6)
        self.assertEqual(len(result["originals"]), 1)
        self.assertEqual(result["coverage"]["validation"]["observations"], 4080)
        self.assertEqual(result["coverage"]["validation"]["originals"], 1)
        self.assertEqual(result["coverage"]["validation"]["versions"], 40)
        self.assertEqual({r["source_id"] for r in result["inputs"]}, {result["originals"][0]["source_id"]})
        self.assertEqual(len({r["input_id"] for r in result["inputs"]}), 40)
        self.assertEqual(result["originals"][0]["slots"], [340] * 12)
        self.assertTrue(all(m["purpose"] != "Part-10f" for m in result["manifests"]))

    def test_registered_raw_slot_recovery_also_applies_to_generation(self):
        import pickle

        self.options.pop("observations")
        self.options["fixture"] = "recovery.json"
        raw = self.base / "recovery"
        pose = np.ones((20, 1, 17, 3))
        pose[..., 2] = np.arange(17)
        for name, data in [
            ("joints/1/100.pickle", pickle.dumps(dict(enumerate(pose, 90)))),
            ("volleyball_ball_annotation/1/100.txt", b"2 3\n" * 41),
            ("videos/1/annotations.txt", b"100.jpg r_set\n"),
        ]:
            path = raw / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        save(
            self.base / "recovery.json",
            dict(
                raw_root="recovery",
                reader="volleyball-raw-v1",
                version="raw-toy",
                roster={"validation": ["1-100"]},
                slot_ids={"1-100": {str(t): [7] for t in range(90, 110)}},
                hashes={str(p.relative_to(raw)): sha(p) for p in raw.rglob("*") if p.is_file()},
            ),
        )
        r = self.prepare("C0", "C2")
        with np.load(self.base / "shared" / r["inputs"][0]["observable"]) as obs:
            self.assertEqual(np.flatnonzero(obs["occupied"]).tolist(), [7])
            self.assertTrue((obs["xy"][:, 7] == 1).all())
            self.assertTrue((obs["xy"][:, 0] == 0).all())
        self.assertEqual(r["manifests"][0]["slots"], [7])

    def test_raw_exclusions_survive_audit_handoff_even_for_whole_slot_and_clip(self):
        import pickle

        self.options.pop("observations")
        self.options["fixture"] = "explicit.json"
        raw = self.base / "explicit"
        pose = np.zeros((20, 12, 17, 3))
        pose[..., 2] = np.arange(17)
        pose[:, [0, 7], :, :2] = [10, 3]
        for name, data in [
            ("joints/1/100.pickle", pickle.dumps(dict(enumerate(pose, 90)))),
            ("volleyball_ball_annotation/1/100.txt", b"2 3\n" * 41),
            ("videos/1/annotations.txt", b"100.jpg r_set\n"),
        ]:
            path = raw / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        valid = (pose[..., :2] != 0).any(-1)
        for scope in ["point", "slot", "clip"]:
            with self.subTest(scope=scope):
                if scope == "point":
                    valid[5, 7, 3] = False
                elif scope == "slot":
                    valid[:, 7] = False
                else:
                    valid[:] = False
                save(
                    self.base / "explicit.json",
                    dict(
                        raw_root="explicit",
                        reader="volleyball-raw-v1",
                        version="masked-" + scope,
                        roster={"validation": ["1-100"]},
                        observed={"1-100": valid.tolist()},
                        hashes={str(p.relative_to(raw)): sha(p) for p in raw.rglob("*") if p.is_file()},
                    ),
                )
                result = self.prepare("C0", "C1", "C2", "C15")
                self.assertEqual(result["coverage"]["validation"]["observations"], int(valid.sum()))
                for row in result["inputs"]:
                    with (
                        np.load(self.base / "shared" / row["observable"]) as obs,
                        np.load(self.base / "shared" / row["evaluation_only"]) as truth,
                    ):
                        np.testing.assert_array_equal(truth["reference_observed"], valid)
                        np.testing.assert_array_equal(obs["occupied"], valid.any(axis=(0, 2)))
                        np.testing.assert_array_equal(obs["observed"], valid & ~truth["missing"])
                        self.assertFalse((truth["missing"] & ~valid).any())
                        np.testing.assert_array_equal(obs["xy"][~valid], pose[..., :2][~valid])
                if scope == "clip":
                    self.assertTrue(all(m["skipped"] for m in result["manifests"]))

    def test_source_video_cannot_span_registered_splits_even_when_unrequested(self):
        from contextlib import redirect_stderr

        path = self.base / "sources.json"
        data = read(path)
        data["roster"]["test"] = [dict(video=1, anchor=200, file="unused.npz", sha256="a" * 64)]
        save(path, data)
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.prepare("C1")
        self.assertIn("video", err.getvalue())

    def test_mixed_generators_cannot_resume_or_extend_same_registration(self):
        from contextlib import redirect_stderr

        self.prepare("C1")
        (path,) = (self.base / "shared/Verify/missing/protocols").glob("*.json")
        registered = read(path)
        registered.setdefault("implementation", {})["streams.py"] = "1" * 64
        save(path, registered)
        for op in ("resume", "regenerate"):
            with self.subTest(op=op), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                self.prepare("C1", "C2", operation=op)
            self.assertIn("implementation", err.getvalue())
        self.assertEqual(len(list((self.base / "shared/Verify/missing/manifests").glob("*.json"))), 3)

    def test_single_c0_needs_only_version_and_does_not_claim_seeds(self):
        path = self.base / "protocol.json"
        save(path, {"version": "sample-v1"})
        single = self.prepare("C0")
        self.assertEqual(single["manifests"], [])
        save(path, {**self.seeds, "seeds": [777, 888, 999]})
        self.assertEqual(single["inputs"], self.prepare("C0")["inputs"])
        self.assertFalse((self.base / "shared/Verify/missing/protocols").exists())
        save(path, self.seeds)
        combined = self.prepare("C0", "C1")
        self.assertEqual(single["inputs"], combined["inputs"][:1])
