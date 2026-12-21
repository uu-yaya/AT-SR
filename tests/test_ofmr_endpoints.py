"""V08。独立于 M-A、M-B，只核 PAD 和完整 SOR 的已有读数。"""

import unittest
from unittest.mock import patch
import numpy as np
from tests.test_ofmr import sample, state
from tests import test_ofmr_verify as upstream
from utils.experiment import ofmr_cli
from utils.experiment.scoring import ofmr_endpoints as audit
from utils.experiment.predict import ofmr
from utils.io import read


def fixture(two=False):
    x = sample()
    ref = x.copy()
    x[6:11, 0, 10] = 0
    x[1, 0, 10] = 0
    x[:, 0, 9] = 0
    x[19, 0, 10] = np.nan
    obs = np.isfinite(x).all(-1) & (x != 0).any(-1)
    z = state(x, obs)
    # 同一关节末帧非有限，端点局部可用，正式写回因整轨迹异常全失败。
    z.update(
        source_frames=np.arange(90, 110),
        persons=np.array([7]),
        accepted=np.zeros_like(obs),
        xoff=x.copy(),
    )
    miss = np.zeros_like(obs)
    miss[6:11, 0, 10] = True
    miss[:, 0, 9] = True
    ordered = [[0, 10, 5], [0, 10, 2]]
    if two:
        ordered.append([0, 10, 11])
    offsets = np.zeros_like(obs)
    for p, j, t in ordered:
        offsets[t, p, j] = True
        ref[t, p, j, 0] += 30
    z["alarm"][:] = False
    z["alarm"][3, 0, 10] = True
    z["accepted"][5, 0, 10] = True
    return (
        z,
        dict(reference=ref, offset=offsets, missing=miss),
        np.array([30.0]),
        ordered,
    )


class Endpoints(unittest.TestCase):
    def test_unwritten_and_native(self):
        z, truth, scale, order = fixture()
        self.assertFalse(
            ofmr.recover(z, z["xoff"], z["accepted"], "M-B")["written"].any()
        )
        d = audit.clip(z, truth, scale, order, "C5")
        self.assertEqual(len(d["missing"]), 25)
        (e,) = d["endpoints"]
        self.assertEqual(
            (e["slot"], e["frame"], e["accepted"], e["changed"]), (7, 95, True, False)
        )
        self.assertEqual(len(e["links"]), 5)
        self.assertEqual(
            d["comparison"],
            dict(shared=[0], d12_only=[], pad_only=[1], d12_n=1, pad_n=2),
        )
        total = audit.counts([d])
        self.assertEqual(
            (total["n"], total["associated"], total["detected"], total["modified"]),
            (1, 5, 1, 0),
        )
        self.assertEqual((total["input_nme"], total["output_nme"]), (1, 1))
        self.assertEqual(
            audit.compare_sets({1, 2}, {2, 3}),
            dict(shared=[2], d12_only=[1], pad_only=[3], d12_n=2, pad_n=2),
        )

    def test_shared_and_missed(self):
        z, truth, scale, order = fixture(True)
        z["xoff"][5, 0, 10, 0] += 30
        d = audit.clip(z, truth, scale, order, "C7")
        self.assertIsNone(d["comparison"])
        total = audit.counts([d])
        self.assertEqual(
            (
                total["n"],
                total["associated"],
                total["detection_rate"],
                total["modification_rate"],
            ),
            (2, 5, 0.5, 0.5),
        )
        self.assertEqual((total["input_nme"], total["output_nme"]), (1, 0.5))
        z["xoff"][11, 0, 10, 0] += 1
        with self.assertRaisesRegex(ValueError, "modification"):
            audit.clip(z, truth, scale, order, "C7")

    def test_invalid_and_empty(self):
        z, t, s, o = fixture()
        for invalid in (0.0, float("nan"), 4.9):
            with self.assertRaisesRegex(ValueError, "P0"):
                audit.clip(z, t, np.array([invalid]), o, "C6")
        t["missing"][:, :, 10] = False
        d = audit.clip(z, t, s, o, "C6")
        total = audit.counts([d])
        self.assertEqual(
            (total["n"], total["associated"], total["modified"]), (0, 0, 0)
        )
        self.assertIsNone(total["detection_rate"])
        self.assertIsNone(total["output_nme"])
        z["left_frame"][6, 0, 10] = 4
        with self.assertRaises(ValueError):
            audit.clip(z, t, s, o, "C6")

    def test_upstream_only(self):
        test = upstream.Verify()
        self.addCleanup(test.doCleanups)
        test.source()

        def score(run, blocked=None):
            return test.f.cli(
                ofmr_cli.score,
                "--score-ofmr",
                run,
                "--binding",
                run.parents[1] / "private.json",
                "--d12",
                blocked=blocked,
            )

        run = test.issue(test.stage())
        with (
            patch.object(ofmr, "recover", side_effect=AssertionError),
            patch.object(ofmr, "restore_missing", side_effect=AssertionError),
        ):
            r = read(score(run))
            self.assertEqual([d["condition"] for d in r["D12"]], ["C7", "C5"])
            self.assertEqual(r["actual"], 4)
            src = run / (read(run / "predictions.json")[0]["token"] + ".npz")
            saved = src.read_bytes()
            src.write_bytes(b"wrong")
            with patch.object(audit, "evaluation", side_effect=AssertionError):
                score(run, blocked="digest")
            src.write_bytes(saved)
            self.assertEqual(r["D12"], read(score(run))["D12"])
        test.request.pop("draws")
        no = test.issue(test.stage(conditions=["C0"]))
        score(no, blocked="D12")
