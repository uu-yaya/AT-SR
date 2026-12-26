"""不读取真实数据，核对独立入口、方案差异和跨阶段封存。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

import numpy as np
import yaml

from utils.experiment.nba import __main__ as cli, matrix, recognition, training
from utils.io import read, save, sha


class TestNBAMatrix(unittest.TestCase):
    def test_matrix(self):
        spec, plan, pairs = matrix.load()
        self.assertEqual((len(plan), len(pairs)), (214, 122))
        self.assertEqual(set(spec["recognition"]), matrix.CONDITIONS)
        self.assertEqual(
            len(
                recognition._comparison_rows(
                    recognition._comparison_indices(plan, pairs)
                )
            ),
            346,
        )
        for c in ("C2", "C6", "NBA-S1", "NBA-S2", "NBA-VB", "C13", "C14"):
            self.assertEqual(
                {d for k, d, m in plan if k == c and m == "AT-SR-N"}, {1, 2, 3}
            )
        self.assertEqual({m for k, d, m in plan if k == "C14"}, {"w/o RMFM", "AT-SR-N"})

    def test_protocol_change(self):
        with TemporaryDirectory() as tmp:
            alt = Path(tmp) / "experiment.yaml"
            for edit in ("method", "span", "seeds"):
                x = matrix.load()[0]
                if edit == "method":
                    x["recognition"]["NBA-S2"].remove("AT-SR-R")
                elif edit == "span":
                    x["max_span"] = 7
                else:
                    x["seeds"].reverse()
                alt.write_text(yaml.safe_dump(x))
                with patch.object(matrix, "SPEC", alt), self.assertRaises(ValueError):
                    matrix.load()

    def test_same_input_per_arm(self):
        x = np.zeros((72, 12, 17, 2))
        x[:, 1:4] = (310.0, 405.0)
        x[:, 1:4, 11:13, 1] += 25.0
        x[39, 1, 10, 0] += 110.0
        v = np.any(x != 0, axis=-1) * 0.9
        obj = np.ones((72, 2, 3))
        for a in (x, v, obj):
            a.flags.writeable = False
        key = "10-1"
        reader = Mock(return_value=(x, v, obj))
        make = matrix.provider(reader, "validation")
        with patch.object(
            matrix.perturb, "prepare", wraps=matrix.perturb.prepare
        ) as prep:
            for method in (
                "Unrepaired",
                "AT-SR-N",
                "Naive-Rep-N",
                "w/o OFMR",
                "w/o ITRC",
            ):
                self.assertTrue(np.isfinite(make(key, "NBA-S2", 1, method)).all())
            prep.assert_called_once()
        with patch.object(
            matrix.repair, "repair", wraps=matrix.repair.repair
        ) as upstream:
            pre = make(key, "C14", 1, "w/o RMFM")
            post = make(key, "C14", 1, "AT-SR-N")
            upstream.assert_called_once()
            self.assertFalse(pre.flags.writeable or post.flags.writeable)
            self.assertTrue(np.any(pre != post))
        reader.assert_called_once_with(key)

    def test_authorization_before_io(self):
        with patch.object(
            cli.readiness, "require_verified", side_effect=AssertionError
        ):
            for stage in ("train", "predict", "score"):
                argv = [stage, "--output", "unused", "--verification", "not-opened"]
                if stage != "train":
                    argv += ["--training-dir", "not-opened"]
                if stage == "score":
                    argv += ["--predictions", "not-opened"]
                with self.assertRaisesRegex(ValueError, "authorization"):
                    cli.execute(cli.parse(argv))

    def test_end_to_end_with_mock_inputs(self):
        # Only exercise orchestration and scoring. Never create a trainable model.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            verify = root / "verified.json"
            save(verify, {"mode": "Verify"})
            model, pred, out = (root / k for k in ("model", "pred", "out"))

            def train(output, **unused):
                output.mkdir()
                (output / "model.pt").write_bytes(b"fixture")
                save(
                    output / "trained.json", dict(model_sha256=sha(output / "model.pt"))
                )

            def selected(*args):
                return (lambda batch: (batch, None)), sha(model / "model.pt")

            keys = tuple(f"fake{i}-1" for i in range(30))
            truth = np.arange(30) % 9
            series = np.random.default_rng(55).normal(size=(214, 30, 9)).astype("f4")
            indices = {e: i for i, e in enumerate(matrix.load()[1])}

            def synthetic(key, *item):
                return series[indices[item], keys.index(key)]

            def run(stage, output, *extra):
                return cli.execute(
                    cli.parse(
                        [
                            stage,
                            "--verification",
                            str(verify),
                            "--output",
                            str(output),
                            *extra,
                        ]
                    )
                )

            opts = ["--training-dir", str(model), "--authorize-test"]

            def score():
                return run("score", out, *opts, "--predictions", str(pred))

            with (
                patch.object(cli.readiness, "require_verified", side_effect=sha),
                patch.object(training, "train", side_effect=train),
                patch.object(training, "native_clip", side_effect=AssertionError),
                patch.object(matrix, "provider", return_value=synthetic),
                patch.object(recognition, "STREAM_SHAPE", (9,)),
                patch.object(recognition, "selected", side_effect=selected),
                patch.object(recognition, "roster", return_value=keys),
                patch.object(recognition, "_annotations", return_value=truth) as labels,
            ):
                run("train", model, "--authorize-train")
                seal = run("predict", pred, *opts, "--device", "cpu")
                for path in (
                    verify,
                    model / "model.pt",
                    model / "trained.json",
                    seal,
                    pred / "scores.npy",
                ):
                    raw = path.read_bytes()
                    path.write_bytes(raw + b" ")
                    with self.assertRaises(ValueError):
                        score()
                    path.write_bytes(raw)
                labels.assert_not_called()
                results = read(score())
                labels.assert_called_once_with(keys)
                self.assertEqual(len(results["pairs"]), 122)
                self.assertEqual(len(results["three_states"]), 168)
                self.assertEqual(len(results["versions"]), 214)
                for r in results["pairs"]:
                    diff = np.subtract(r["PF"], r["NF"])
                    np.testing.assert_allclose(r["delta_MCA_pp"], 100 * diff / 30)


if __name__ == "__main__":
    unittest.main()
