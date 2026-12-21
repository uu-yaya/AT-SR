"""V08 的标签只在合成准备和验封后评分可见。"""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from utils.io import read, save, sha
from utils.experiment.inputs.mpgcn_validation import prepare
from utils.experiment.predict import mpgcn_validation as pred
from utils.experiment.scoring import mpgcn_validation as scoring


class Synthetic(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        spec = prepare(out=self.root)
        self.pub = Path(spec["public"])
        self.binding = Path(spec["binding"])

    def predict(self, model="A"):
        out = self.root / model
        out.mkdir()
        run = pred.predict(self.pub, model=model, epoch=1, out=out)
        return dict(
            source=Path(run["seal"]),
            seal_sha256=run["seal_sha256"],
            binding=self.binding,
            epoch=1,
            model=model,
        )

    def test_aggregate(self):
        for model, first, last in [("A", 700, 0), ("B", 698, 1)]:
            args = self.predict(model)
            obj = read(args["source"])
            self.assertEqual(obj["rows"][0]["prediction"], 0)
            self.assertEqual(obj["rows"][0]["scores"][:2], [1.0, 1.0])
            with patch.object(pred, "predict", side_effect=AssertionError):
                r = scoring.score(**args)
            self.assertEqual(r["denominator"], 773)
            self.assertEqual(r["correct"], first + last)
            self.assertEqual(
                [sum(r["batch_correct"][:-1]), r["batch_correct"][-1]], [first, last]
            )
            self.assertEqual(r["correct"], sum(r["matrix"][i][i] for i in range(8)))
            self.assertEqual(r["sizes"], 48 * [16] + [5])

    def test_verify_before_labels(self):
        kw = self.predict()
        path = kw["source"]
        d = read(path)
        with patch.object(scoring, "join", side_effect=AssertionError):
            for k, v in [("epoch", 2), ("model", "B"), ("seal_sha256", "0" * 64)]:
                with self.subTest(k=k), self.assertRaises(ValueError):
                    scoring.score(**(kw | {k: v}))
            for change in [
                lambda r: r["rows"].pop(),
                lambda r: r["rows"][-1].update(member=r["rows"][0]["member"]),
                lambda r: r["rows"][-1].update(member="synthetic/validation/9999"),
                lambda r: r["rows"][-1].update(prediction=7),
                lambda r: r["rows"][0].update(prediction=1),
                lambda r: r["rows"][0].update(scores=[1.0] * 7),
                lambda r: r["meta"]["classes"].reverse(),
                lambda r: r["meta"].update(epoch=True),
                lambda r: r["meta"].update(model_sha256="0" * 64),
                lambda r: r["meta"].update(version={}),
                lambda r: r["meta"]["sizes"].__setitem__(-1, 16),
                lambda r: r["padded_tail"].reverse(),
                lambda r: r["padded_tail"][0]["scores"].__setitem__(3, 0.03125),
            ]:
                item = deepcopy(d)
                change(item)
                save(path, item)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    scoring.score(**(kw | dict(seal_sha256=sha(path))))
            save(path, d)
            path.write_bytes(path.read_bytes().replace(b"1.0,", b"NaN,", 1))
            with self.assertRaises(ValueError):
                scoring.score(**(kw | dict(seal_sha256=sha(path))))
        save(path, d)
        self.assertEqual(scoring.score(**kw)["correct"], 700)

    def test_reject_wrong_binding(self):
        kw = self.predict()
        labels = read(self.binding)
        labels["rows"][-1] = labels["rows"][0]
        save(self.binding, labels)
        with self.assertRaises(ValueError):
            scoring.score(**kw)

    def test_no_private_path(self):
        with patch.object(
            pred, "batch", side_effect=lambda *a, **kw: read(self.binding)
        ):
            with self.assertRaises(PermissionError):
                self.predict()
        self.assertFalse((self.root / "A/round.json").exists())
        with self.assertRaises(ValueError):
            pred.predict(self.binding, model="A", epoch=1, out=self.root)
        ticket = read(self.pub)
        save(self.pub, dict(ticket, labels=[]))
        with self.assertRaises(ValueError):
            self.predict("B")

    def test_author_tail(self):
        report = pred.author_tail()
        self.assertEqual(report["model_before"], report["model_after"])
        self.assertEqual(report["padded_size"], 16)
        direct, cropped = report["direct"], report["cropped"]
        for a, b in zip(direct, cropped, strict=True):
            self.assertEqual(
                (a["member"], a["prediction"]), (b["member"], b["prediction"])
            )
            self.assertEqual(len(a["scores"]), 8)
            self.assertLessEqual(
                max(abs(x - y) for x, y in zip(a["scores"], b["scores"], strict=True)),
                max(1, max(map(abs, a["scores"]))) * 1e-5,
            )

    def test_tail(self):
        rows = pred.records([str(i) for i in range(5)], torch.eye(5, 8))
        self.assertEqual(pred.compare_tail(rows, rows, 1e-5), 0)
        for bad in [rows[::-1], rows[:-1], rows + [rows[-1]]]:
            with self.assertRaises(ValueError):
                pred.compare_tail(rows, bad, 1e-5)
        swapped = deepcopy(rows)
        swapped[1]["scores"][7] = 0.001
        with self.assertRaises(ValueError):
            pred.compare_tail(rows, swapped, 1e-5)
        tie = deepcopy(rows)
        tie[0]["scores"][1] = 1.0
        changed = deepcopy(tie)
        changed[0]["scores"][1] = 1.0000001192092896
        changed[0]["prediction"] = 1
        with self.assertRaises(ValueError):
            pred.compare_tail(tie, changed, 1e-5)
        with self.assertRaises(ValueError):
            pred.records(["s"], torch.full((1, 8), torch.inf))
