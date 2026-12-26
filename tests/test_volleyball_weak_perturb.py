"""仅合成坐标。WS-41 分域、共用清单、七档方向与整窗重抽。"""

from importlib import import_module
import unittest
from unittest.mock import patch

import numpy as np

from utils.experiment.inputs import selection
from utils.experiment.inputs.streams import research_stream
from utils.experiment.volleyball_weak.runner import perturb as ws
from utils.experiment.volleyball_weak.runner.perturb_verify import check_regions

whole41 = import_module("experiments.volleyball-weak.recovery.whole41")


def make():
    x = np.zeros((41, 12, 17, 2), np.float32)
    x[:, :6, :, 0] = 100 + np.arange(17)
    x[:, :6, :, 1] = 40
    x[:, :6, [11, 12], 1] = 60
    x[5:10, 1] = 0
    x[2:6, 3, 6] = 0
    return x


def plan(draw=1, split="validation", sample_id="2-1"):
    return ws.prepare(make(), split=split, sample_id=sample_id, draw=draw)


class WeakPerturbTests(unittest.TestCase):
    def test_keys(self):
        reference = plan()
        for other in (plan(2), plan(1, "train"), plan(sample_id="2-2")):
            self.assertFalse(
                np.array_equal(reference.masks["rand"], other.masks["rand"])
            )
            self.assertFalse(
                np.array_equal(reference.offsets().points, other.offsets().points)
            )
            self.assertNotEqual(
                reference.whole[1]["miss_id"], other.whole[1]["miss_id"]
            )
        for value in (-1, True, 4, 0.5):
            with self.assertRaises(ValueError):
                plan(value)
        for sid in ("2-01", "02-1", "2--1", "2-x", ""):
            with self.assertRaises(ValueError):
                plan(sample_id=sid)
        with self.assertRaises(ValueError):
            plan(split="val")
        with self.assertRaises(ValueError):
            plan().observable("C0")
        with self.assertRaises(ValueError):
            plan(0).observable("C1")
        with self.assertRaises(ValueError):
            plan().observable("C15")

    def test_xy_only(self):
        x = make()
        a = ws.prepare(x, split="validation", sample_id="2-1", draw=0)
        x[:] = -1
        y = a.observable("C0")
        self.assertEqual(y.dtype, np.float64)
        y.fill(0)
        np.testing.assert_array_equal(a.observable("C0"), make())
        x.flat[1] = np.nan
        for invalid in (x, make()[:20], make()[..., 0]):
            with self.assertRaises(ValueError):
                ws.prepare(invalid, split="train", sample_id="0-12", draw=1)
        a = plan()
        before = a.observable("C5")
        a.observable("C5").fill(9)
        np.testing.assert_array_equal(a.observable("C5"), before)
        np.testing.assert_array_equal(before[a.masks["rand"]], 0)
        np.testing.assert_array_equal(a.observable("C6")[a.masks["part"]], 0)

    def test_common_conditions(self):
        a = plan()
        for c in ws.CONDITIONS:
            y = a.observable(c)
            self.assertEqual(
                (type(y), y.shape, y.dtype), (np.ndarray, (41, 12, 17, 2), np.float64)
            )
            np.testing.assert_array_equal(y[~a.observed], 0)
        b = plan()
        for c in reversed(ws.CONDITIONS):
            np.testing.assert_array_equal(a.observable(c), b.observable(c))
        t, m, j = a.offsets().index
        self.assertGreater(len(t), 0)
        self.assertEqual(len(t), (int(a.eligible.sum()) + 10) // 20)
        for c, k in zip(
            ("C8", "C9", "C3", "C10", "C11", "C12", "C4"),
            (0.5, 0.75, 1, 1.25, 1.5, 1.75, 2),
            strict=True,
        ):
            diff = a.observable(c) - a.xy
            self.assertEqual(np.count_nonzero(diff.any(-1)), len(t))
            np.testing.assert_allclose(
                diff[t, m, j], a.offsets().unit * k * a.scale[m, None], atol=1e-12
            )
        for c, src, mask in [
            ("C5", "C4", "rand"),
            ("C6", "C4", "part"),
            ("C7", "C3", "rand"),
        ]:
            y = a.observable(src)
            y[a.masks[mask]] = 0
            np.testing.assert_array_equal(a.observable(c), y)

    def test_long_pair_and_independent_rng(self):
        a = plan()
        check_regions(a, "part", 5)
        check_regions(a, "long", 10)
        expected = research_stream(a.seed, dict(a.key, purpose="Part-10f")).choice(
            30, 6, replace=False
        )
        np.testing.assert_array_equal(
            a.regions["long"][:, 0] + 6 * a.regions["long"][:, 1], expected
        )
        for m, q, t in a.regions["long"].tolist():
            start = research_stream(
                a.seed, dict(a.key, purpose="Part-10f"), position=[m, q]
            ).integers(32)
            self.assertEqual(t, start)
        x, y = a.observable("WS-S1"), a.observable("WS-S2")
        np.testing.assert_array_equal(x.any(-1), y.any(-1))
        np.testing.assert_array_equal(x.any(-1), a.observed & ~a.masks["long"])
        t, m, j = a.offsets("long").index
        np.testing.assert_allclose(
            (y - x)[t, m, j], 2 * a.scale[m, None] * a.offsets("long").unit
        )
        self.assertEqual((x != y).any(-1).sum(), len(t))
        self.assertFalse(a.masks["rand"][t, m, j].any())
        self.assertFalse(np.array_equal(a.offsets("long").points, a.offsets().points))

    def test_transfer_and_uniform(self):
        a = plan()
        with patch.object(
            ws, "_weights", side_effect=AssertionError("C13 read weighted policy")
        ):
            uniform = a.observable("C13")
        self.assertFalse(np.array_equal(uniform, a.observable("WS-FS")))
        for alt in ("position_uniform", "fs_p999"):
            self.assertEqual(a.offsets(alt).pool, a.offsets().pool)
        with patch.object(selection, "select", wraps=selection.select) as call:
            b = plan()
            b.observable("WS-S2")
            b.observable("WS-FS")
            b.observable("C4")
            b.observable("C8")
        self.assertEqual(len(call.call_args_list), 3)
        long, fs, main = [c.args for c in call.call_args_list]
        self.assertEqual(
            [k[3]["protocol"] for k in (long, fs, main)],
            [ws.PROTOCOL + s for s in ("/part-10f", "/fs-transfer", "")],
        )
        np.testing.assert_array_equal(long[-1], main[-1])
        self.assertFalse(np.array_equal(fs[-1], main[-1]))

    def test_whole(self):
        for d in (1, 2, 3):
            x, m, record = whole41.prepare(make(), "2-1", d)
            a = plan(d)
            np.testing.assert_array_equal(x, a.observable("C14"))
            np.testing.assert_array_equal(m, a.whole[0])
            self.assertEqual(record, a.whole[1])
        blank = np.zeros_like(make())
        a = ws.prepare(blank, split="validation", sample_id="2-1", draw=1)
        self.assertTrue(a.whole[1]["skipped"])
        for c in ws.CONDITIONS:
            self.assertFalse(a.observable(c).any())
