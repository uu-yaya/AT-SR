"""WS-41 v1 冻结。仅核对名册与摘要，故障注入全部使用临时副本。"""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from utils.experiment.volleyball_weak import freeze
from utils.experiment.volleyball_weak.runner import model_support, protocol

FOLDER = freeze.ROOT / freeze.FOLDER


class WeakFreeze(unittest.TestCase):
    def test_approved_scope(self):
        state = freeze.check()
        self.assertEqual(state["status"], "Frozen")
        self.assertFalse(state["execution_authorized_by_freeze"])
        spec = freeze.read(FOLDER / "protocol.json")
        self.assertEqual(len(spec["conditions"]), 18)
        self.assertEqual(len(spec["recognition"]), 13)
        self.assertEqual(len(spec["versions"]), 218)
        self.assertEqual(len(spec["comparisons"]), 125)
        self.assertEqual(
            sum(1 if c == "C0" else 3 for c, _, _ in spec["comparisons"]), 351
        )
        self.assertFalse(spec["common20"]["recognition"])
        self.assertEqual(spec["common20"]["thresholds"]["R"], 0.746136236718743)
        self.assertEqual(spec["detection"]["cutoffs"]["R"], 0.766192800052835)
        self.assertEqual(spec["detection"]["cutoffs"]["W"], 0.8524561386391806)
        self.assertEqual(
            spec["training"]["split"],
            {"train": [31, 2720], "validation": [8, 773], "test": [16, 1337]},
        )

    def test_change_rejected(self):
        for name in (
            "protocol.json",
            "split.json",
            "verification.json",
            "verification.sha256",
        ):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                bundle = Path(tmp) / "frozen"
                shutil.copytree(FOLDER, bundle)
                path = bundle / name
                if name.endswith(".json"):
                    obj = freeze.read(path)
                    if name == "protocol.json":
                        obj["controls"]["detection"]["W"] = 0.5
                    elif name == "split.json":
                        obj["parts"]["train"]["videos"][0] = obj["parts"]["test"][
                            "videos"
                        ][0]
                    else:
                        obj["training_started"] = True
                    path.write_text(json.dumps(obj))
                    if name == "verification.json":
                        (bundle / "verification.sha256").write_text(freeze.digest(path))
                else:
                    path.write_text("0" * 64)
                with self.assertRaises(ValueError):
                    freeze.check(bundle=bundle)

    def test_freeze_is_not_stage_authorization(self):
        for stage in ("train", "predict", "score"):
            with self.subTest(stage=stage):
                protocol.require_frozen(protocol.FROZEN, stage)
                with patch.object(
                    model_support,
                    "register",
                    side_effect=AssertionError("input access"),
                ):
                    with self.assertRaisesRegex(ValueError, "authorization"):
                        model_support.Inputs(protocol.FROZEN, stage, False)

    def test_stale_runtime_refused(self):
        with patch.object(protocol, "verify", return_value={"stale": True}):
            with self.assertRaisesRegex(ValueError, "Stale"):
                protocol.require_frozen(protocol.FROZEN, "train")
