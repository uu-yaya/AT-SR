"""F02 仅检验内存中合成登记与角色隔离，无模型、磁盘或真实来源。"""

from unittest import TestCase
from unittest.mock import Mock, patch
from copy import deepcopy

from utils.experiment import preflight_sources as api
from utils.experiment import preflight_source_volleyball as vb
from utils.experiment.preflight import digest


class Sources(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = api.synthetic_sources()

    def test_coverage_and_tampering(self):
        baseline = api.verify_sources(self.sources)
        self.assertEqual(
            {k: (v["videos"], v["members"]) for k, v in baseline["coverage"].items()},
            {"train": (31, 2720), "validation": (8, 773), "test": (16, 1337)},
        )
        raw = self.sources["raw"]
        src = raw["train"]
        row = src[0]
        for field, changed in [
            ("anchor", src[1]["anchor"]),
            ("video", raw["test"][0]["video"]),
            ("persons", list(reversed(row["persons"]))),
            ("frames", [f + 1 for f in row["frames"]]),
            ("ball_frames", [f + 1 for f in row["ball_frames"]]),
            ("ball", src[1]["ball"]),
            ("xy", src[1]["xy"]),
            ("formal_eligible", True),
            ("sha256", "f" * 64),
        ]:
            with self.subTest(field=field), patch.dict(row, {field: changed}):
                with self.assertRaisesRegex(ValueError, r"train/raw\[0\].*" + field):
                    api.verify_sources(self.sources)
        load = Mock(side_effect=AssertionError)
        with (
            patch.dict(row, {"video": raw["test"][0]["video"]}),
            self.assertRaisesRegex(ValueError, "video"),
        ):
            api.project(self.sources, "train", "train", load_private=load)
        load.assert_not_called()
        missing = row.copy()
        del missing["ball"]
        for change in (
            [missing, *src[1:]],
            [src[1], src[0], *src[2:]],
            [*src[:-1], src[0]],
            src[1:],
        ):
            with patch.dict(raw, {"train": change}), self.assertRaises(ValueError):
                api.verify_sources(self.sources)
        for override in (
            dict(mode="Formal"),
            dict(formal_eligible=True),
            dict(adapter="other"),
            dict(approved=True),
        ):
            with self.assertRaises(ValueError):
                api.verify_sources(self.sources | override)
        self.assertEqual(api.verify_sources(self.sources), baseline)

    def test_role_fields_are_isolated(self):
        for role, split in [
            ("train", "test"),
            ("calibrate", "validation"),
            ("validate", "test"),
            ("predict", "train"),
            ("score", "validation"),
        ]:
            with self.assertRaises(ValueError):
                api.project(self.sources, role, split)
        prepared = api.project(self.sources, "prepare", "test")
        self.assertIn("video", prepared["rows"][0])
        self.assertNotIn("label", prepared["rows"][0])
        with patch.dict(self.sources, {"raw": None}):
            public = api.project(self.sources, "predict", "test")
        row = public["rows"][0]
        self.assertNotIn("video", row)
        self.assertTrue(prepared["rows"][0]["observed"][3, 0, 1])
        self.assertFalse(row["observed"][3, 0, 1])
        for key in ("label", "manifest", "reference", "truth", "raw", "artificial"):
            with patch.dict(row, {key: 0}), self.assertRaisesRegex(ValueError, key):
                api.verify_view(public, "predict", "test")
        with self.assertRaises(ValueError):
            api.verify_view(public | dict(formal_eligible=True), "predict", "test")
        row["ball"][0, 0] += 1
        with self.assertRaisesRegex(ValueError, "ball"):
            api.verify_view(public, "predict", "test")
        self.assertNotEqual(
            row["ball"][0, 0], self.sources["observed"][0]["ball"][0, 0]
        )

    def test_single_split_and_no_test_reads(self):
        original = vb.roster
        for role, split in [
            ("train", "train"),
            ("calibrate", "train"),
            ("validate", "validation"),
        ]:

            def guarded(key):
                self.assertEqual(key, split)
                return original(key)

            vb.reference.cache_clear()
            with (
                patch.object(vb, "roster", side_effect=guarded),
                patch.object(api, "synthetic_sources", side_effect=AssertionError),
            ):
                if role == "calibrate":
                    with (
                        patch.object(vb, "ball_track", side_effect=AssertionError),
                        patch.object(vb, "private_rows", side_effect=AssertionError),
                    ):
                        view = api.synthetic_view(role, split)
                    self.assertNotIn("ball", view["rows"][0])
                else:
                    view = api.synthetic_view(role, split)
                    self.assertIn("ball", view["rows"][0])
                self.assertEqual("label" in view["rows"][0], role == "train")
                self.assertEqual(view["split"], split)

    def test_all_scores_before_labels(self):
        for role, split in [("validate", "validation"), ("predict", "test")]:
            view = api.synthetic_view(role, split)
            predictions = [
                dict(member=r["member"], scores=[0.0] * 8) for r in view["rows"]
            ]
            with patch.object(vb, "private_rows", side_effect=AssertionError):
                seal, pin = api.seal_scores(view, predictions)
            private = Mock(side_effect=api.synthetic_private)
            for field, change in [
                ("scores", [0.0] * 7),
                ("member", predictions[0]["member"]),
                ("label", 2),
                ("scores", [0.0] * 7 + [float("nan")]),
            ]:
                with (
                    patch.dict(predictions[-1], {field: change}),
                    self.assertRaises(ValueError),
                ):
                    api.seal_scores(view, predictions)
            broken = deepcopy(seal)
            broken["predictions"][-1]["scores"][0] = 1.0
            with self.assertRaisesRegex(ValueError, "pin"):
                api.score(broken, pin, private)
            partial = seal | {"predictions": predictions[:-1]}
            with self.assertRaisesRegex(ValueError, "coverage"):
                api.score(partial, digest(partial), private)
            private.assert_not_called()
            altered = api.synthetic_private(split)
            altered[-1]["label"] = (altered[-1]["label"] + 1) % 8
            with self.assertRaisesRegex(ValueError, "label"):
                api.score(seal, pin, lambda _: altered)
            vb.reference.cache_clear()
            with patch.object(vb, "rows", side_effect=AssertionError):
                result = api.score(seal, pin, private)
            private.assert_called_once_with(split)
            self.assertEqual(len(result["rows"]), len(predictions))
            self.assertNotIn("label", seal["predictions"][0])
            self.assertEqual(digest(seal), pin)
