"""T23 围绕三个公开入口执行。盲预测时不允许读取回放的私有回执。"""

from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from io import StringIO
from unittest.mock import patch

from atsr.recognition import main as predict
from utils.experiment.scoring.score import main as score
from utils.io import read, save
from tests.test_research_replay import ReplayFixture


class Handoff(ReplayFixture):
    def setUp(self):
        super().setUp()
        self.start("C5", "C6")
        self.report, self.batch = self.replay()
        self.public = Path(self.batch["public"])
        self.labels = self.base / "labels.json"

    def command(self, main, *argv):
        with (
            patch("sys.argv", ["test", *map(str, argv)]),
            redirect_stdout(StringIO()) as buf,
        ):
            main()
        return Path(buf.getvalue().strip())

    def predict(self):
        return self.command(
            predict, "--verify-handoff", self.public, "--run-name", "trial"
        )

    def score(self, run):
        return self.command(
            score, run, "--verify-handoff", self.report, "--labels", self.labels
        )

    def test_blind_handoff_and_full_identity(self):
        private = self.report.parent / "evaluation_only"
        paths = [
            private,
            self.report,
            self.root,
            self.ref,
            self.base / "100.npz",
            self.base / "weights.json",
        ]
        for p in paths:
            p.rename(p.with_suffix(".hidden"))
        run = self.predict()
        for p in paths:
            p.with_suffix(".hidden").rename(p)
        save(self.labels, {"1-100": 1})
        self.assertTrue((run / "predictions_frozen.json").exists())
        data = read(self.score(run))
        self.assertEqual(len(data["joined"]), 6)
        self.assertEqual(
            {row["identity"]["input_id"] for row in data["joined"]},
            {i["input_id"] for i in self.data["inputs"]},
        )
        self.assertEqual({row["label"] for row in data["joined"]}, {1})
        self.assertFalse(data["formal"])

    def test_deny_attempts_during_real_predict_entry(self):
        from utils.experiment.predict import handoff

        save(self.labels, {"1-100": 1})
        log = self.public.parent / "logs.json"
        save(log, {"label": 1})
        for name in (
            self.labels,
            log,
            self.report,
            self.ref,
            self.base / "weights.json",
            self.base / "100.npz",
            self.batch["inputs"][0]["evaluation_only"],
            self.gen["artifact"],
            self.gen["acceptance"]["path"],
        ):
            with (
                self.subTest(path=name),
                patch.object(
                    handoff, "probe", side_effect=lambda *_: Path(name).read_bytes()
                ),
                self.assertRaises(PermissionError),
            ):
                self.predict()
        self.predict()

    def test_prediction_must_be_sealed_before_scoring(self):
        run = self.predict()
        pred = run / "predictions.json"
        save(pred, [])
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.score(run)
        self.assertIn("seal", err.getvalue())
        self.assertNotIn("labels.json", err.getvalue())

    def test_no_cross_batch_or_unregistered_labels(self):
        run = self.predict()
        self.start("C7")
        other, _ = self.replay()
        orig = self.report
        self.report = other
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.score(run)
        self.assertIn("binding", err.getvalue())
        self.report = orig
        save(self.labels, {"1-200": 1})
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.score(run)
        self.assertIn("labels", err.getvalue())

    def test_new_worker_thread_cannot_read_labels_and_guard_expires(self):
        from concurrent.futures import ThreadPoolExecutor
        from utils.experiment.predict import handoff

        save(self.labels, {"1-100": 1})

        def outside(_):
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(read, self.labels).result()

        with (
            patch.object(handoff, "probe", side_effect=outside),
            self.assertRaises(PermissionError),
        ):
            self.predict()
        self.assertEqual(read(self.labels), {"1-100": 1})
        self.predict()

    def test_score_binds_class_order_to_generation_even_if_report_is_resaved(self):
        from utils.experiment.inputs.build import fingerprint

        run = self.predict()
        save(self.labels, {"1-100": 1})
        self.batch["classes"].reverse()
        self.report = self.report.parent / (fingerprint(self.batch) + ".json")
        save(self.report, self.batch)
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.score(run)
        self.assertIn("classes", err.getvalue())

    def test_score_checks_what_the_prediction_actually_observed(self):
        import numpy as np
        from utils.experiment.inputs.build import fingerprint
        from utils.io import sha

        ticket = read(self.public)
        row = self.batch["inputs"][0]
        p = Path(row["observable"])
        with np.load(p) as f:
            obs = dict(f)
        obs["xy"].fill(0)
        np.savez_compressed(p, **obs)
        ticket["inputs"][0]["sha256"] = row["observable_sha256"] = sha(p)
        self.public = p.parent / (fingerprint(ticket) + ".json")
        save(self.public, ticket)
        self.batch.update(public=str(self.public), public_sha256=sha(self.public))
        self.report = self.report.parent / (fingerprint(self.batch) + ".json")
        save(self.report, self.batch)
        run = self.predict()
        save(self.labels, {"1-100": 1})
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.score(run)
        self.assertIn("observable_id", err.getvalue())

    def test_t23_swapped_exports_with_correct_file_hashes_are_not_the_same_input(self):
        from utils.experiment.inputs.build import fingerprint
        from utils.io import sha

        self.register((100, 200))
        self.start("C0", stage="--missing-manifests")
        self.report, self.batch = self.replay()
        ticket = read(self.batch["public"])
        a, b = [Path(i["observable"]) for i in self.batch["inputs"]]
        left, right = a.read_bytes(), b.read_bytes()
        a.write_bytes(right)
        b.write_bytes(left)
        for row, public in zip(self.batch["inputs"], ticket["inputs"], strict=True):
            public["sha256"] = row["observable_sha256"] = sha(row["observable"])
        self.public = a.parent / (fingerprint(ticket) + ".json")
        save(self.public, ticket)
        self.batch.update(public=str(self.public), public_sha256=sha(self.public))
        self.report = self.report.parent / (fingerprint(self.batch) + ".json")
        save(self.report, self.batch)
        run = self.predict()
        self.assertEqual(len(read(run / "predictions.json")), 2)
        save(self.labels, {"1-100": 1, "1-200": 0})
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.score(run)
        self.assertIn("observable_id", err.getvalue())
