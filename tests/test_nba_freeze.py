"""在没有本地工作目录、权重和 NBA 原始数据的检出中核对冻结协议。"""

import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest import TestCase

from utils.experiment.nba import freeze


class FrozenProtocol(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        receipt = json.loads((freeze.ROOT / freeze.VERIFICATION).read_bytes())
        upstream = json.loads((freeze.ROOT / freeze.UPSTREAM).read_bytes())["files"]
        self.external = {f"models/mpgcn/{name}" for name in upstream}.intersection(
            receipt["sources"]
        )
        for name in [
            *receipt["sources"],
            freeze.VERIFICATION,
            freeze.BUNDLE + "/verification.sha256",
        ]:
            if name not in self.external:
                dst = self.root / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                copyfile(freeze.ROOT / name, dst)

    def test_offline(self):
        result = freeze.check(self.root)
        self.assertEqual(result["status"], "Frozen")
        self.assertEqual(result["upstream_by_manifest_only"], len(self.external))
        self.assertGreater(len(self.external), 0)
        with self.assertRaises(ValueError):
            freeze.check(self.root, installed=True)

    def test_reject_changed_records_and_implementation(self):
        for name in (
            freeze.PROTOCOL,
            freeze.SPLIT,
            freeze.VERIFICATION,
            freeze.UPSTREAM,
            "experiments/nba/experiment.yaml",
            "utils/experiment/nba/repair.py",
            "utils/experiment/nba/recognition.py",
            "config/nba/mpgcn.yaml",
        ):
            with self.subTest(name=name):
                dst = self.root / name
                src = dst.read_bytes()
                dst.write_bytes(src + b" ")
                with self.assertRaises(ValueError):
                    freeze.check(self.root)
                dst.write_bytes(src)
        dst = self.root / sorted(self.external)[0]
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("unverified source")
        with self.assertRaises(ValueError):
            freeze.check(self.root)

    def test_assignment(self):
        manifest = json.loads((self.root / freeze.PROTOCOL).read_bytes())
        split = json.loads((self.root / freeze.SPLIT).read_bytes())
        self.assertFalse(manifest["execution_authorized_by_freeze"])
        self.assertEqual(len(set(manifest["conditions"])), 18)
        self.assertEqual(len(manifest["comparisons"]), 122)
        self.assertEqual(
            sum(
                (1 if k == "C0" else 3) * len(group)
                for k, group in manifest["recognition"].items()
            ),
            214,
        )
        games = manifest["validation_indices_in_sorted_official_train_zero_based"]
        self.assertEqual(len(set(games)), 30)
        self.assertTrue(set(games) <= set(range(151)))
        self.assertEqual(
            [split["parts"][s]["clips"] for s in ("train", "validation", "test")],
            [6096, 1528, 1548],
        )
