"""从三个公开入口验收已登记的合成输入，重建阶段不准抽样。"""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch
import numpy as np
import yaml

from tests.test_missing_manifests import MaskFixture, ROOT
from utils.experiment.inputs.build import main
from utils.io import read, save


class ReplayFixture(MaskFixture):
    def setUp(self):
        super().setUp()
        self.xy[:, 1:] = 0
        self.xy[:, 0] = [10, 20]
        self.xy[:, 0, 11:13, 1] += 10
        self.register()
        save(
            self.base / "weights.json", dict(version="only-test", weights=[1 / 17] * 17)
        )
        self.cfg = self.base / "run.yaml"
        self.root = self.base / "shared"

    def start(self, *conditions, stage="--offset-inputs"):
        opts = dict(self.options, conditions=list(conditions), operation="resume")
        if stage == "--offset-inputs" and set(conditions) != {"C13"}:
            opts["fixture_weights"] = "weights.json"
        self.cfg.write_text(
            yaml.safe_dump(
                dict(
                    schema="atsr.experiment.v2",
                    project_root=str(ROOT),
                    dataset=str(ROOT / "config/datasets/volleyball_group.yaml"),
                    p0=opts,
                )
            )
        )
        self.ref = self.call(stage)
        self.gen = read(self.ref)
        self.data = read(self.gen["artifact"])
        return self.data["inputs"]

    def call(self, *args):
        with redirect_stdout(StringIO()) as buf:
            main(["--experiment", str(self.cfg), *map(str, args)])
        return Path(buf.getvalue().strip())

    def replay(self, op="--replay"):
        with (
            patch("numpy.random.default_rng", side_effect=AssertionError),
            patch("numpy.random.Generator", side_effect=AssertionError),
        ):
            ref = self.call(op, self.ref)
        return ref, read(ref)

    def rejected(self, pattern, op="--replay"):
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.replay(op)
        self.assertRegex(err.getvalue(), pattern)


class Replay(ReplayFixture):
    def test_t17_t20_removed_arrays_and_unavailable_weights(self):
        rows = self.start("C5", "C6", "C7")
        orig = {}
        for row in rows:
            for key in ("observable", "evaluation_only"):
                src = self.root / row[key]
                if src.exists():
                    with np.load(src) as f:
                        orig[row[key]] = dict(f)
                    src.unlink()
        _, replayed = self.replay()
        self.assertEqual(replayed["operation"], "replay")
        self.assertEqual(len(replayed["inputs"]), 9)
        for row, ref in zip(rows, replayed["inputs"], strict=True):
            self.assertEqual(row["input_id"], ref["identity"]["input_id"])
            for key in ("observable", "evaluation_only"):
                with np.load(ref[key]) as f:
                    for name, expected in orig[row[key]].items():
                        np.testing.assert_array_equal(f[name], expected, strict=True)
        self.rejected("cache|No such file", "--reuse")
        self.start("C13")
        (self.base / "weights.json").unlink()
        self.assertEqual(len(self.replay()[1]["inputs"]), 3)
        self.assertEqual(self.replay("--reuse")[1]["operation"], "reuse")
        self.ref = self.call("--regenerate", self.ref)
        regenerated = read(self.ref)
        self.assertEqual(regenerated["experiment"], self.gen["experiment"])
        self.replay()
        self.assertGreater(regenerated["generation"]["directions_generated"], 0)
        self.assertEqual(regenerated["generation"]["directions_reused"], 0)
        self.assertEqual(regenerated["acceptance"], self.gen["acceptance"])

    def test_t18_unchanged_coordinates_do_not_prove_order_or_regions(self):
        rows = self.start("C5")
        first = rows[0]
        for role, field in (
            ("offsets/manifests", "off_id"),
            ("directions/records", "direction_id"),
        ):
            path = self.root / "Verify" / role / (first[field] + ".json")
            document = read(path)
            old = path.read_bytes()
            points = document["points"]
            if field == "off_id":
                points[0], points[1] = points[1], points[0]
            else:
                points[0]["angle"] += 0.01
            save(path, document)
            self.rejected(r"points.*expected.*got")
            path.write_bytes(old)
        self.xy[:, 0, ::2] = 0
        self.xy[:, 0, 1::2] = 0
        self.xy[:, 0, 10] = [3, 5]
        self.register()
        rows = self.start("C2", stage="--missing-manifests")
        doc = next(m for m in self.data["manifests"] if m["regions"][0]["added"] == 0)
        path = self.root / "Verify/missing/manifests" / (doc["miss_id"] + ".json")
        doc["regions"].clear()
        save(path, doc)
        self.rejected("regions.*expected.*got")

    def test_t19_cache_wrong_position_and_missing_trust(self):
        rows = self.start("C5")
        row = rows[0]
        path = self.root / row["observable"]
        with np.load(path) as f:
            data = dict(f)
        with np.load(self.root / row["evaluation_only"]) as f:
            t, m, j = np.argwhere(f["offset"])[0]
        data["xy"][t, m, j] = self.xy[t, m, j]
        np.savez_compressed(path, **data)
        self.rejected("xy at .*expected.*got", "--reuse")
        self.replay()
        seal = Path(self.gen["acceptance"]["path"])
        seal.unlink()
        self.rejected("No such file|missing")
        self.assertFalse(seal.exists())

    def test_nonoffset_replay_and_version_drift(self):
        for conditions in [("C0", "C1", "C2", "C15"), ("C14",)]:
            rows = self.start(*conditions, stage="--missing-manifests")
            self.assertEqual(len(self.replay()[1]["inputs"]), len(rows))
        save(self.base / "protocol.json", dict(self.seeds, seeds=[5, 4, 36]))
        self.rejected("protocol")

    def test_first_replay_covers_every_new_row_and_failure_is_preserved(self):
        from utils.experiment.inputs import reconstruction

        self.register((100, 200))
        with patch.object(
            reconstruction, "reconstruct", wraps=reconstruction.reconstruct
        ) as build:
            rows = self.start("C10", "C3", "C13")
        self.assertEqual(len(rows), 18)
        self.assertEqual(build.call_count, len(rows))
        self.assertEqual(self.gen["independent_checks"], len(rows))
        entry = rows[0]
        path = (
            self.root / "Verify/directions/records" / (entry["direction_id"] + ".json")
        )
        wrong = read(path)
        wrong["points"][0]["unit"][0] = 0
        save(path, wrong)
        self.rejected("unit")
        failed = next((self.base / "workdir/inputs/replay").glob("*/failure.json"))
        self.assertIn("unit", read(failed)["difference"])
        self.assertFalse(read(failed)["ok"])
        self.assertFalse(list(failed.parent.glob("public/*.json")))

    def test_t19_t20_compare_members_before_cache_digest(self):
        self.xy[1, 0, 0] = 0
        self.register()
        rows = self.start("C5", "C6")
        a, b = [
            self.root / next(i for i in rows if i["condition"] == k)["evaluation_only"]
            for k in ("C5", "C6")
        ]
        with np.load(a) as f, np.load(b) as g:
            data = dict(f)
            other = g["missing"]
        point = np.argwhere(data["offset"])[0]
        extra = np.argwhere(other & ~data["missing"])[0]
        saved = a.read_bytes()
        for pos in (point, extra, (1, 0, 0)):
            bad = data["missing"].copy()
            bad[tuple(pos)] = True
            np.savez_compressed(a, **dict(data, missing=bad))
            self.rejected("missing at .*expected False, got True", "--reuse")
            a.write_bytes(saved)
        self.replay("--reuse")

    def test_mixed_generation_retains_pending_but_only_exports_ready(self):
        self.register((100, 200))
        rows = self.start("C5", "C1", stage="--missing-manifests")
        self.assertEqual(self.gen["independent_checks"], 6)
        _, data = self.replay()
        self.assertEqual(len(data["pending"]), 6)
        self.assertEqual({i["identity"]["condition"] for i in data["inputs"]}, {"C1"})
        self.assertEqual(len(data["inputs"]), 6)
        self.assertEqual(len(read(data["public"])["inputs"]), 6)
        self.assertEqual({i["condition"] for i in data["pending"]}, {"C5"})
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(len(i["screening"]) == 2 for i in data["pending"]))

    def test_first_check_rejects_wrong_label_key_and_input_id(self):
        from utils.experiment.inputs import offset_inputs
        from utils.experiment.inputs.build import fingerprint

        original = offset_inputs.publish_condition

        def wrong(artifacts, clip, row, *rest):
            original(artifacts, clip, row, *rest)
            row[field] = "wrong"
            if field == "label_key":
                row["input_id"] = fingerprint(
                    {
                        k: v
                        for k, v in row.items()
                        if k
                        not in ("observable", "evaluation_only", "files", "input_id")
                    }
                )

        for field in ("label_key", "input_id"):
            with (
                self.subTest(field=field),
                patch.object(offset_inputs, "publish_condition", side_effect=wrong),
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit),
            ):
                self.start("C5")
            self.assertIn(field, err.getvalue())

    def test_check_c14_trace_is_separate_from_identity(self):
        rows = self.start("C14", stage="--check-c14")
        self.assertIn("trace", rows[0])
        self.assertEqual(len(self.replay()[1]["inputs"]), 3)
        self.assertEqual(len(self.replay("--reuse")[1]["inputs"]), 3)
        self.ref = self.call("--regenerate", self.ref)
        self.assertEqual(len(self.replay()[1]["inputs"]), 3)

    def test_t19_equal_size_pool_replacement_fails_at_member_before_digest(self):
        row = self.start("C6")[0]
        path = self.root / "Verify/offsets/manifests" / (row["off_id"] + ".json")
        selection = read(path)
        segments = selection["bounds"]["segments"]
        segments[0][2] += 1
        save(path, selection)
        self.rejected(r"segments\[0\]\[2\].*expected.*got")

    def test_reconstruction_version_drift_stops_before_cache(self):
        from utils.experiment.inputs import acceptance

        self.start("C5")
        versions = acceptance.verifier_version()
        self.assertIn("reconstruction.py", versions)
        versions["reconstruction.py"] = "changed"
        with patch.object(acceptance, "verifier_version", return_value=versions):
            self.rejected("reconstruction.py", "--reuse")
