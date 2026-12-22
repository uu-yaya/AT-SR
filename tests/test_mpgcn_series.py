"""V09–10 仅使用合成票据。"""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import torch
from utils.io import read, save, sha
from utils.experiment.inputs.mpgcn_validation import prepare
from utils.experiment.predict import mpgcn_series as produce
from utils.experiment.scoring import mpgcn_series as review
from utils.experiment import mpgcn_series as spec


class Ledger(TestCase):
    directory: TemporaryDirectory
    root: Path
    pub: Path
    labels: Path
    series: dict
    claims: dict

    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.root = Path(cls.directory.name).resolve()
        ticket = prepare(out=cls.root)
        cls.pub = Path(ticket["public"])
        cls.labels = Path(ticket["binding"])
        run = cls.root / "ties"
        run.mkdir()
        cls.series = produce.issue(cls.pub, scenario="tie", out=run)
        cls.claims = review.score(
            Path(cls.series["series"]),
            series_sha256=cls.series["series_sha256"],
            binding=cls.labels,
            out=run,
        )

    def check(self, src=None):
        file = src if src else Path(self.claims["ledger"])
        return review.review(
            file,
            ledger_sha256=sha(file),
            series=Path(self.series["series"]),
            series_sha256=self.series["series_sha256"],
            binding=self.labels,
        )

    def test_tie_and_replay(self):
        with patch.object(spec.Probe, "forward", side_effect=AssertionError):
            result = self.check()
        self.assertEqual(
            (result["epoch"], result["correct"], result["ties"], result["entries"]),
            (32, 735, [32, 47], 50245),
        )
        loaded = produce.reload(
            Path(self.series["series"]),
            series_sha256=self.series["series_sha256"],
            epoch=32,
        )
        self.assertEqual(loaded["state_sha256"], result["state_sha256"])
        self.assertEqual(loaded["compared"], 773)

    def test_zero(self):
        out = self.root / "zero"
        out.mkdir()
        r = produce.issue(self.pub, scenario="zero", out=out)
        doc = Path(r["series"])
        args = dict(series_sha256=r["series_sha256"], binding=self.labels)
        claims = review.score(doc, out=out, **args)
        witness = review.review(
            Path(claims["ledger"]),
            ledger_sha256=claims["ledger_sha256"],
            series=doc,
            **args,
        )
        self.assertEqual((witness["epoch"], witness["correct"]), (1, 0))
        self.assertEqual(len(witness["ties"]), 65)
        self.assertEqual(
            produce.reload(doc, series_sha256=args["series_sha256"], epoch=1)[
                "compared"
            ],
            773,
        )

    def test_false_claim(self):
        doc = read(self.claims["ledger"])
        for corrupt in (
            lambda d: d["rounds"].pop(27),
            lambda d: d["rounds"].__setitem__(28, d["rounds"][27]),
            lambda d: d["rounds"][27].update(correct=773),
            lambda d: d["rounds"][2].update(correct=float(d["rounds"][2]["correct"])),
            lambda d: d["rounds"][5].update(loss=1.2),
            lambda d: d.update(rule="MPCA"),
            lambda d: d.update(run="f" * 32),
            lambda d: d.update(split="test"),
        ):
            with self.subTest(corrupt=corrupt):
                bad = deepcopy(doc)
                corrupt(bad)
                folder = self.root / "fake"
                folder.mkdir(exist_ok=True)
                file = folder / "ledger.json"
                save(file, bad)
                with self.assertRaises(ValueError):
                    self.check(file)

    def test_reject_before_join(self):
        path = Path(self.series["series"])
        doc = read(path)
        other = path.parent / "round-01.json"
        state = path.parent / "state-01.json"
        raw = other.read_bytes()
        checkpoint = state.read_bytes()
        original = path.read_bytes()

        def blocked(m):
            save(path, m)
            with patch.object(review.validation, "join", side_effect=AssertionError):
                with self.assertRaises(ValueError):
                    review.score(
                        path,
                        binding=self.labels,
                        series_sha256=sha(path),
                        out=self.root,
                    )

        try:
            for rounds in [
                doc["rounds"][:27] + doc["rounds"][28:],
                doc["rounds"][:27] + doc["rounds"][26:64],
            ]:
                blocked(dict(doc, rounds=rounds))
            for corrupt in (
                lambda d: d["rows"][-1].update(member=d["rows"][0]["member"]),
                lambda d: d["rows"][0].update(prediction=5),
                lambda d: d["meta"].update(run="e" * 32),
                lambda d: d["meta"].update(mode="Formal"),
                lambda d: d["meta"].update(history="old"),
                lambda d: d["meta"].update(epoch=True),
                lambda d: d["meta"].update(test_labels=[]),
            ):
                item = read(other)
                corrupt(item)
                save(other, item)
                changed = deepcopy(doc)
                changed["rounds"][0]["prediction"] = sha(other)
                blocked(changed)
                other.write_bytes(raw)
            m = read(state)
            m["parameters"]["boundary"]["values"] = [1.0]
            save(state, m)
            changed = deepcopy(doc)
            changed["rounds"][0]["state"] = sha(state)
            blocked(changed)
        finally:
            other.write_bytes(raw)
            state.write_bytes(checkpoint)
            path.write_bytes(original)
        self.assertEqual(sha(path), self.series["series_sha256"])

    def test_replaced_scores_precede_labels_and_selection(self):
        from shutil import copytree

        original = Path(self.series["series"])
        for epoch, index, component in ((1, 737, 1), (65, 771, 0)):
            with self.subTest(epoch=epoch):
                folder = copytree(original.parent, self.root / f"replacement-{epoch}")
                manifest = folder / original.name
                ledger = folder / "ledger.json"
                path = folder / f"round-{epoch:02d}.json"
                record = read(original.parent / path.name)
                if epoch == 1:
                    other = read(folder / "round-32.json")
                    record.update(rows=other["rows"], padded_tail=other["padded_tail"])
                else:
                    # 末批非最大分量变化，类别、直接末批与补齐裁回仍然一致。
                    row = record["rows"][index]
                    self.assertNotEqual(row["prediction"], component)
                    row["scores"][component] = 0.125
                    record["padded_tail"] = record["rows"][-5:]
                save(path, record)
                doc = read(original)
                claims = read(self.claims["ledger"])
                for data in (doc, claims):
                    data["rounds"][epoch - 1]["prediction"] = sha(path)
                save(manifest, doc)
                claims["series_sha256"] = sha(manifest)
                save(ledger, claims)
                args = dict(series_sha256=sha(manifest), binding=self.labels)
                error = rf"Epoch {epoch}: synthetic/validation/{index:04d}.*component {component}"
                with (
                    patch.object(spec.Probe, "forward", side_effect=AssertionError),
                    patch.object(review.validation, "join", side_effect=AssertionError),
                ):
                    with self.assertRaisesRegex(ValueError, error):
                        review.score(manifest, out=self.root, **args)
                    with self.assertRaisesRegex(ValueError, error):
                        review.review(
                            ledger, ledger_sha256=sha(ledger), series=manifest, **args
                        )
        self.assertFalse((self.root / "ledger.json").exists())

    def test_isolation(self):
        with patch.object(
            spec.Probe, "forward", side_effect=lambda *args: read(self.labels)
        ):
            with self.assertRaises(PermissionError):
                produce.issue(self.pub, scenario="tie", out=self.root)
        self.assertFalse((self.root / "series.json").exists())

    def test_restore(self):
        model = spec.Probe("tie", 32)
        self.assertEqual(set(model.state_dict()), {"boundary", "shift"})
        self.assertTrue(
            all(v.dtype == torch.float32 for v in model.state_dict().values())
        )

    def test_unknown_field_precedes_join(self):
        doc = read(self.claims["ledger"])
        doc["rounds"][-1]["test_score"] = 1.0
        f = self.root / "invalid" / "ledger.json"
        f.parent.mkdir()
        save(f, doc)
        with (
            patch.object(review.validation, "join", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            self.check(f)

    def test_swap_run_and_buffer(self):
        root = self.root / "mix"
        root.mkdir()
        r = produce.issue(self.pub, scenario="tie", out=root)
        file = Path(r["series"])
        old = Path(self.series["series"]).parent
        self.assertNotEqual(r["header"]["run"], self.series["header"]["run"])
        index = read(file)
        state = root / "state-01.json"
        pred = root / "round-01.json"
        # 两个运行的首轮得分完全一致，混换任一登记仍应阻断。
        self.assertEqual(read(pred)["rows"], read(old / pred.name)["rows"])
        for target, field in ((state, "state"), (pred, "prediction")):
            raw = target.read_bytes()
            target.write_bytes((old / target.name).read_bytes())
            altered = deepcopy(index)
            altered["rounds"][0][field] = sha(target)
            save(file, altered)
            with (
                patch.object(review.validation, "join", side_effect=AssertionError),
                self.assertRaises(ValueError),
            ):
                review.score(
                    file, binding=self.labels, series_sha256=sha(file), out=root
                )
            target.write_bytes(raw)
        item = read(state)
        item["buffers"]["shift"]["values"] = [0.0]
        save(state, item)
        index["rounds"][0]["state"] = sha(state)
        save(file, index)
        with self.assertRaises(ValueError):
            produce.reload(file, series_sha256=sha(file), epoch=1)

    def test_review_cli(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import sys
        from utils.experiment.ofmr_cli import score

        argv = [
            "atsr-score",
            "--review-mpgcn",
            self.claims["ledger"],
            "--series",
            self.series["series"],
            "--series-sha256",
            self.series["series_sha256"],
            "--ledger-sha256",
            self.claims["ledger_sha256"],
            "--binding",
            str(self.labels),
            "--output-root",
            str(self.root),
        ]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as capture:
            score()
        report = read(capture.getvalue().strip())
        self.assertTrue(report["ok"])
        self.assertFalse(report["formal_eligible"])
        self.assertEqual(report["epoch"], 32)


class Registration(TestCase):
    def test_v1_scope(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "series.json"
            header = spec.header("0" * 32, "tie")
            header.pop("contract")
            header["schema"] = "atsr.verify.synthetic.series.v1"
            header["version"]["files"]["utils/experiment/mpgcn_series.py"] = (
                "13b4f3f1f133f552ca82be5dcca6c69d956bf798828eaea00f2aa122515a889f"
            )
            rounds = [
                dict(epoch=e, state="a" * 64, prediction="b" * 64) for e in range(1, 66)
            ]
            save(path, dict(header=header, rounds=rounds))
            self.assertEqual(spec.manifest(path, sha(path))[0], header)
            for change in ("scenario", "reader"):
                bad = deepcopy(header)
                if change == "scenario":
                    bad[change] = "first50"
                else:
                    bad["version"]["files"]["utils/readers/volleyball_roster.py"] = (
                        "f" * 64
                    )
                save(path, dict(header=bad, rounds=rounds))
                with self.assertRaises(ValueError):
                    spec.manifest(path, sha(path))

    def test_epoch50_probe(self):
        old = spec.checkpoint(spec.Probe("tie", 50), spec.header("0" * 32, "tie"), 50)
        head = spec.header("0" * 32, "first50")
        self.assertEqual(spec.Probe("first50", 50).boundary.item(), 737)
        self.assertGreater(spec.Probe("first50", 32).boundary.item(), 737)
        with self.assertRaises(ValueError):
            spec.restore(old, head, 50)
