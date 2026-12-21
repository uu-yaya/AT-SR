"""V14。只读消融输入，独立定位骨架和精度两类变化。"""

from unittest.mock import patch
import unittest

import numpy as np

from tests.test_ofmr_fill import gap, recovery
from utils.experiment import ofmr_cli
from utils.experiment.predict import ofmr, rmfm as predict
from utils.experiment.scoring import (
    ofmr_handoff as skeleton,
    rmfm_handoff as feature,
    rmfm,
)
from utils.io import read


class Skeleton(unittest.TestCase):
    def test_native_and_cancellation(self):
        a, b, t = gap(width=5)
        mask = t["missing"]
        manual = mask.copy()
        manual[6] = False
        r = skeleton.changes(mask, a, b, manual)
        self.assertEqual((r["explicit"], r["native"]), (5, 1))
        self.assertEqual([p[0] for p in r["moved"]], [6, 7, 9, 10])
        self.assertEqual(r["native_affected"], [[6, 0, 10]])
        self.assertEqual(r["status"], [])
        b["write"][8, 0, 10] = False
        self.assertEqual(skeleton.changes(mask, a, b, manual)["status"], [[8, 0, 10]])
        b["write"][8, 0, 10] = True
        a["coordinates"][mask] = 0
        b["coordinates"][mask] = [1e-6, 0]
        self.assertFalse(skeleton.changes(mask, a, b, manual)["affected"])
        b["coordinates"][6, 0, 10] = [0.8e-6, 0.8e-6]
        b["coordinates"][4, 0, 10] = [100, 0]
        self.assertEqual(skeleton.changes(mask, a, b, manual)["affected"], [[6, 0, 10]])

    def test_receipt(self):
        cli, issue, private, out = recovery(self, conditions=["C0", "C5", "C6"])
        a, b = issue("M-A"), issue("M-B")

        def run(*runs, blocked=None):
            return read(
                cli(
                    ofmr_cli.score,
                    "--score-recovery",
                    *runs,
                    "--binding",
                    private,
                    "--p6",
                    "--output-root",
                    out,
                    blocked=blocked,
                )
            )

        with patch.object(ofmr, "recover", side_effect=AssertionError):
            r = run(a, b)
            self.assertEqual(r["actual"], 4)
            self.assertEqual([x["condition"] for x in r["rounds"]], ["C5", "C6"])
            self.assertEqual(run(b, a)["rounds"], r["rounds"])
            self.assertEqual(run(b, a)["members"], r["members"])
            run(b, blocked="Expected")
            m = r["members"][0]
            for method, run_path in [("M-A", a), ("M-B", b)]:
                with np.load(run_path / m["p6"]["file"]) as x:
                    for key in ("coordinates", "post_valid", "write", "M_remain"):
                        self.assertEqual(
                            m["p6"]["tensors"][method][key]["shape"], list(x[key].shape)
                        )


class Precision(unittest.TestCase):
    def test_both_crossings(self):
        pre = np.zeros((*rmfm.SHAPE, 1))
        post = pre.copy()
        plus, minus = (2, 2, 0, 0), (2, 3, 0, 0)
        post[plus] = post[minus] = np.pi / 2
        pre[plus] = np.pi / 2 + 1.01e-6
        pre[minus] = np.pi / 2 - 0.995e-6
        p = feature.precision(pre, post)
        self.assertEqual(p["only_float64"], [list(plus)])
        self.assertEqual(p["only_float32"], [list(minus)])
        self.assertEqual(len(p["crossings"]), 2)
        self.assertTrue(p["ok"])
        one = pre.copy()
        one[minus] = post[minus]
        two = pre.copy()
        two[plus] = post[plus]
        clips = [
            dict(token=k, p6=feature.precision(x, post), audit=dict(ok=True))
            for k, x in zip("abc", [pre, one, two])
        ]
        r = feature.clips(clips)
        self.assertEqual(r["float32"], ["a", "c"])
        self.assertEqual(r["float64"], ["a", "b"])
        self.assertEqual(r["only_float32"], ["c"])
        self.assertEqual(r["only_float64"], ["b"])
        self.assertEqual(r["local_tokens"], ["a", "c"])
        self.assertEqual(feature.clips(clips[::-1]), r)
        with self.assertRaises(ValueError):
            feature.clips(clips + clips[:1])

    def test_cast_nonfinite(self):
        raw = np.zeros((*rmfm.SHAPE, 1))
        post = raw.copy()
        raw[0, 2, 0, 0] = np.finfo(float).max
        r = feature.precision(raw, post)
        self.assertFalse(r["ok"])
        self.assertEqual(r["float32"]["pre_invalid"], [[0, 2, 0, 0]])
        self.assertEqual(r["float32"]["changed"], [])
        self.assertFalse(
            feature.clips([dict(token="bad", p6=r, audit=dict(ok=True))])["ok"]
        )
        with self.assertRaises(ValueError):
            feature.precision(np.zeros_like(raw, dtype=np.int32), post)

    def test_no_c14(self):
        cli, issue, binding, out = recovery(self, conditions=["C0", "C6"])
        ticket = cli(
            ofmr_cli.inputs,
            "--prepare-rmfm",
            issue("M-B"),
            "--binding",
            binding,
            "--output-root",
            out,
        )
        pair = cli(ofmr_cli.predict, "--rmfm", ticket, "--run-name", "pair")
        with patch.object(predict, "features", side_effect=AssertionError):
            cli(
                ofmr_cli.score,
                "--score-rmfm",
                pair,
                "--p6",
                "--binding",
                pair.parents[1] / "private.json",
                "--output-root",
                out,
                blocked="C14",
            )

    def test_c14_without_detector_replay(self):
        from tests import test_input_batches, test_pad_verify
        from tests.test_ofmr_verify import Verify
        from utils.experiment.inputs.build import fingerprint
        from utils.io import sha, bits
        from utils.experiment.predict import ofmr_upstream

        b = test_input_batches.InputBatches()
        b.setUp()
        self.addCleanup(b.doCleanups)
        b.as_test((100,))
        b.start("C14", stage="--missing-manifests")
        batch = b.batch(["C14"], b.ref)
        path = next(b.base.rglob(fingerprint(batch) + ".json")).resolve()
        upstream = Verify()
        upstream.f = test_pad_verify.VerifyPAD()
        upstream.f.cfg = b.cfg
        upstream.request = dict(
            schema="atsr.ofmr.verify.v1",
            mode="Verify",
            scope="synthetic-Verify",
            adapter="volleyball_hrnet",
            split="test",
            batch_receipt=str(path),
            batch_sha256=sha(path),
            experiments=["3.2"],
            conditions=["C14"],
            draws=[1],
        )
        cli = upstream.f.cli
        run = upstream.issue(upstream.stage())

        def prepare(key, run):
            return cli(
                ofmr_cli.inputs,
                key,
                run,
                "--binding",
                run.parents[1] / "private.json",
                "--output-root",
                b.base,
            )

        ticket = prepare("--prepare-recovery", run)
        restored = cli(
            ofmr_cli.predict,
            "--recover-ofmr",
            ticket,
            "--method",
            "M-B",
            "--run-name",
            "B",
        )
        feature_ticket = prepare("--prepare-rmfm", restored)
        pair = cli(ofmr_cli.predict, "--rmfm", feature_ticket, "--run-name", "pair")

        def review(key):
            return read(
                cli(
                    ofmr_cli.score,
                    "--score-rmfm",
                    pair,
                    key,
                    "--binding",
                    pair.parents[1] / "private.json",
                    "--output-root",
                    b.base,
                )
            )

        with (
            patch.object(ofmr_upstream, "predict", side_effect=AssertionError),
            patch.object(predict, "features", side_effect=AssertionError),
            patch.object(ofmr, "recover", side_effect=AssertionError),
        ):
            f = review("--p6")
            d = review("--d14")
            self.assertEqual(f["seal"], d["seal"])
            self.assertEqual(f["p6"]["model_input"], "not_run")
            self.assertEqual(len(d["D14"]["C14"]), 8)
            m = f["members"][0]
            self.assertEqual(f["p6"]["rounds"][0]["local_tokens"], [m["token"]])
            with np.load(pair / m["p6"]["file"]) as arrays:
                for key in ("pre", "post"):
                    self.assertEqual(
                        bits(arrays[key].astype(np.float32)),
                        m["p6"]["float32"][key]["sha256"],
                    )
            self.assertEqual(review("--p6")["p6"], f["p6"])
