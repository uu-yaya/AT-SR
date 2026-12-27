"""使用合成预测和回执核验 WS-41 导出，无需原始标签、模型或运行目录。"""

import csv
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from utils.io import bits, read, sha

pub = import_module("experiments.volleyball-weak.cloud.publish")
audit = import_module("experiments.volleyball-weak.cloud.verify_results")
FAKE = "a" * 64


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True))
    return sha(path)


class Publish(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 完整冻结矩阵配合合成样本。保留一个空恢复分母和正、负翻转各自的非空样本。
        cls.plan = read(pub.FROZEN / "protocol.json")
        spec, versions, pairs = audit.matrix.load()
        rows = audit.rec._comparison_rows(versions, pairs)
        cls.keys = [f"{i % 16}-{i}" for i in range(1337)]
        seed = spec["bootstrap_seed"]
        y = np.arange(1337) % 8
        rng = np.random.default_rng(34)
        pred = rng.integers(0, 8, (218, 1337))
        pred[versions.index(("C1", 1, "Unrepaired"))] = y
        metrics = list(audit.metric_rows(versions, pred, y))
        draws = np.random.default_rng(seed).integers(16, size=(10000, 16))
        group, weights = audit.rec._clusters(cls.keys, seed)
        exceeds = np.ones((351, 1337), bool)
        cls.scores = dict(
            schema="ws41.mpgcn.score.v1",
            verification=pub.STAMP,
            model=FAKE,
            classes=cls.plan["training"]["classes"],
            seed=seed,
            bootstrap=10000,
            videos=16,
            bootstrap_weights=bits(weights),
            review_required=False,
            flip_review=[],
            versions=metrics,
            summary=list(audit.rec._summary(metrics)),
            pairs=list(
                audit.comparison_rows(pairs, rows, pred, y, exceeds, group, draws)
            ),
            three_states=list(audit.states(versions, pred, y)),
        )
        cls.seal = dict(
            schema="ws41.mpgcn.predictions.v1",
            verification=pub.STAMP,
            model=FAKE,
            implementation=sha(audit.rec.__file__),
            keys=cls.keys,
            classes=cls.plan["training"]["classes"],
            versions=versions,
            comparisons=list(rows),
            activity_labels_opened=False,
            files=dict.fromkeys(audit.rec.ARTIFACTS, FAKE),
        )

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        self.root = path / FAKE
        self.output = path / "archive"
        self.audit = self.root / "final-test.json"
        folder = self.root / "predict"
        runs = folder / "runs"
        train = runs / "train"
        train.mkdir(parents=True)
        (runs / "predict").mkdir()
        (self.root / "score").mkdir()
        self.scores_file = self.root / "score/scores.json"
        setup = write(
            train / "setup.json",
            dict(
                verification=pub.STAMP,
                plan=self.plan["training"],
                train_sha256=FAKE,
                validation_sha256=FAKE,
            ),
        )
        self.epochs = train / "epochs.json"
        history = [
            dict(
                epoch=i,
                updates=i * 170,
                loss=1 / i,
                correct=701 if i in (22, 30) else 700,
                setup=setup,
                validation_sha256=FAKE,
                checkpoint_sha256=FAKE,
            )
            for i in range(1, 66)
        ]
        tr = dict(
            model_sha256=FAKE,
            setup_sha256=setup,
            best_epoch=22,
            epochs_sha256=write(self.epochs, history),
        )
        trained = write(train / "trained.json", dict(tr, verification=pub.STAMP))
        seal = write(runs / "predict/seal.json", dict(self.seal, training=trained))
        cloud = dict(
            schema="ws41.cloud.audit.v1",
            verification=pub.STAMP,
            review_required=False,
            time="2026-12-27T12:00:00+08:00",
            test_labels_opened=False,
            training=dict(
                tr,
                trained_sha256=trained,
                epochs=65,
                validation_clips=773,
                validation_correct=701,
                validation_MCA=100 * 701 / 773,
            ),
            predictions=dict(
                seal_sha256=seal,
                versions=218,
                clips=1337,
                comparison_rows=351,
                flip_review_count=0,
            ),
        )
        write(runs / "predict-audit.json", cloud)
        files = {p.relative_to(runs).as_posix(): sha(p) for p in runs.rglob("*.json")}
        files.update({"predict/" + k: FAKE for k in audit.rec.ARTIFACTS})
        files.update(
            {"train/" + k: FAKE for k in ("train.npy", "validation.npy", "model.pt")}
        )
        for i in range(1, 66):
            files[f"train/epoch-{i:02d}.pt"] = files[
                f"train/validation-{i:02d}.npy"
            ] = FAKE
        stamp = write(
            folder / "predict-return.json",
            dict(schema="ws41.return.v1", phase="predict", core=FAKE, files=files),
        )
        (folder / "remote.sha256").write_text(stamp + "\n")
        scored = write(self.scores_file, dict(self.scores, seal=seal))
        write(
            self.audit,
            dict(
                cloud,
                test_labels_opened=True,
                scoring=dict(
                    scores_sha256=scored,
                    comparisons=125,
                    summaries=78,
                    three_states=171,
                    bootstrap=10000,
                ),
            ),
        )

    def publish(self):
        return pub.publish(self.root, self.audit, self.output)

    def csv(self, name):
        with (self.output / (name + ".csv")).open(
            encoding="utf-8", newline=""
        ) as stream:
            return list(csv.DictReader(stream))

    def test_complete_and_repeatable(self):
        report = self.publish()
        self.assertEqual(report, read(self.output / "audit.json"))
        self.assertEqual(report["final_audit_sha256"], sha(self.audit))
        self.assertEqual(
            report["csv_rows"],
            dict(
                training=65,
                summary=78,
                versions=218,
                pairs=125,
                pair_rounds=351,
                confusion=1744,
                three_states=171,
            ),
        )
        for name, n in report["csv_rows"].items():
            self.assertEqual(len(self.csv(name)), n)
        self.assertEqual(
            [x["epoch"] for x in self.csv("training") if x["selected"] == "1"], ["22"]
        )
        self.assertEqual(self.csv("pairs")[0]["std_pp"], "")
        self.assertEqual(self.csv("summary")[0]["MCA_sd_pp"], "")
        self.assertEqual(
            float(self.csv("pairs")[25]["CI95_low_pp"]),
            self.scores["pairs"][25]["CI95_pp"][0],
        )
        self.assertEqual(
            int(self.csv("pair_rounds")[0]["NF"]), self.scores["pairs"][0]["NF"][0]
        )
        self.assertEqual(self.csv("three_states")[0]["recovered_reason"], "empty group")
        self.assertEqual(self.csv("three_states")[0]["recovered_rate"], "")
        first = self.csv("confusion")[0]
        self.assertEqual(first["true_class"], "r_set")
        self.assertEqual(
            int(first["predicted_l_set"]), self.scores["versions"][0]["confusion"][0][1]
        )
        sums = (self.output / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(sums), 8)
        for line in sums:
            stamp, name = line.split("  ")
            self.assertEqual(stamp, sha(self.output / name))
        with self.assertRaisesRegex(ValueError, "exists"):
            self.publish()
        self.output = self.output.with_name("another")
        self.publish()
        self.assertEqual(sums, (self.output / "SHA256SUMS").read_text().splitlines())

    def test_reject_incomplete_or_pending_audit(self):
        original = read(self.audit)
        for changes in (
            dict(test_labels_opened=False),
            dict(review_required=True),
            dict(training=dict(original["training"], epochs=64)),
            dict(predictions=dict(original["predictions"], clips=1336)),
            dict(scoring=dict(original["scoring"], comparisons=124)),
        ):
            write(self.audit, original | changes)
            with self.assertRaises(ValueError):
                self.publish()
            self.assertFalse(self.output.exists())

    def test_block_changed_sources_and_inside_output(self):
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            pub.publish(self.root, self.audit, self.root / "other")
        for path in [
            self.scores_file,
            self.epochs,
            self.root / "predict/predict-return.json",
        ]:
            raw = path.read_bytes()
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "Digest"):
                self.publish()
            path.write_bytes(raw)
            self.assertFalse(self.output.exists())

    def test_reject_inconsistent_statistics_even_with_new_digest(self):
        for key, field, value in [
            ("versions", "n", 1336),
            ("versions", "MPCA", 1.1),
            ("summary", "rounds", 3),
            ("pairs", "CI95_pp", [0, -1]),
            ("pairs", "PF", [1337]),
            (
                "three_states",
                "recovered",
                dict(numerator=0, denominator=1, rate=0, reason=None),
            ),
        ]:
            with self.subTest(key=key, field=field):
                scores = read(self.scores_file)
                scores[key] = self.scores[key].copy()
                scores[key][0] = scores[key][0] | {field: value}
                report = read(self.audit)
                report["scoring"]["scores_sha256"] = write(self.scores_file, scores)
                write(self.audit, report)
                with self.assertRaises(ValueError):
                    self.publish()
                self.assertFalse(self.output.exists())
                write(self.scores_file, dict(self.scores, seal=scores["seal"]))
