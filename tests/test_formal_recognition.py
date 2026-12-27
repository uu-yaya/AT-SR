"""本文件仅使用合成成员，不需要 CUDA、真实模型或球赛原包。"""

import io
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import torch
from utils.io import sha
from utils.experiment import (
    formal_observed as obs,
    formal_transfer as tr,
    formal_predict as p,
)
from utils.experiment import formal_results as score, formal_timing as timing
from utils.experiment import formal_network as net
from utils.experiment.inputs.build import fingerprint


class FormalRecognition(unittest.TestCase):
    def test_first_max(self):
        counts = [2, 1, 3, 3] + [0] * 61
        rows = [
            dict(
                epoch=i + 1,
                best_epoch=b + 1,
                best_folder=b,
                folder=i,
                best_sha256=str(b),
                correct=c,
                best_correct=counts[b],
            )
            for i, c in enumerate(counts)
            for b in [counts.index(max(counts[: i + 1]))]
        ]
        self.assertEqual(tr.validate_selection(rows, counts), [3, 4])
        rows[3]["best_epoch"] = 4
        with self.assertRaises(ValueError):
            tr.validate_selection(rows, counts)
        with self.assertRaises(ValueError):
            tr.validate_selection(rows[:-1], counts[:-1])

    def test_archive(self):
        with TemporaryDirectory() as d:
            dest = Path(d).resolve() / "root"
            src = dest.with_suffix(".tar.gz")
            with tarfile.open(src, "w:gz") as t:
                info = tarfile.TarInfo("../escape")
                info.size = 5
                t.addfile(info, io.BytesIO(b"wrong"))
            with self.assertRaises(ValueError):
                tr.unpack(src, sha(src), dest)
            self.assertFalse((dest.parent / "escape").exists())

    def test_physical_batch(self):
        x = (
            torch.arange(9, dtype=torch.float32)
            .reshape(9, 1, 1, 1, 1, 1)
            .expand(9, *p.SHAPE)
        )
        padded = p.pad(x)
        self.assertEqual(padded.shape, (16, *p.SHAPE))
        self.assertEqual(padded[:, 0, 0, 0, 0, 0].tolist(), list(range(9)) + [8] * 7)
        with self.assertRaises(ValueError):
            p.pad(x.double())
        with self.assertRaises(ValueError):
            p.pad(x[:0])

    def test_anonymous_binding(self):
        n = 1337
        src = dict(tokens=[str(i) for i in range(n)], sha256="d" * 64)
        rows = [dict(member=k, prediction=0, scores=[1.0] * 8) for k in src["tokens"]]
        doc = dict(
            origin={},
            validation="tag",
            source=fingerprint(src),
            rows=rows,
            physical_input=["a"] * 84,
            inputs=["z"] * n,
            sizes=net.SIZES,
            padded_tail=rows[-9:],
        )
        evidence = dict(
            public=doc["source"],
            rows=fingerprint(doc["inputs"]),
            physical_input=["a"] * 84,
        )

        def check():
            net.validate_piece(doc, {}, "tag", src, evidence)

        check()
        rows[0]["prediction"] = 1
        with self.assertRaises(ValueError):
            check()
        rows[0]["prediction"] = 0
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(ValueError):
            check()
        rows[0], rows[1] = rows[1], rows[0]
        doc["inputs"][6] = "q"
        with self.assertRaises(ValueError):
            check()
        with self.assertRaises(ValueError):
            p.blind(None, dict(src, labels=[]), None)

    def test_timing(self):
        rows = [
            dict(
                index=j,
                members=n,
                pad=16 - n,
                elapsed_ns={k: 1000000 for k in timing.BOUNDARIES},
            )
            for j, n in enumerate(net.SIZES)
        ]
        for value in timing.summarize(rows).values():
            self.assertAlmostEqual(value, 84 / 1337)
        rows[-1]["members"] = 16
        with self.assertRaises(ValueError):
            timing.summarize(rows)
        events = []
        with (
            patch.object(torch.mps, "synchronize", lambda: events.append(1)),
            patch.object(timing, "perf_counter_ns", side_effect=[2, 7]),
        ):
            self.assertEqual(timing.window(lambda: events.append(2)), (None, 5))
        self.assertEqual(events, [1, 2, 1])

    def test_intervals(self):
        cfg = score.tab.config()
        spec = dict(
            draws=10000,
            generator="PCG64",
            numpy=np.__version__,
            quantile="linear",
            reuse="paired",
            seed=1945999976,
            tails=[0.025, 0.975],
            unit="video",
            videos=16,
        )
        y = np.tile(np.arange(8), 2)
        v = list(range(16))
        pred = {k: y.copy() for k in obs.f.matrix()["all"]}
        for d in (1, 2, 3):
            pred[f"Miss-Only:C5:{d}"] = (y + 1) % 8
        tab = score.tab.paired_tables(y, pred, v, cfg, False)
        score.validate_totals(tab, y, pred)
        _, replay = score.intervals(cfg, spec, y, pred, v, tab)
        self.assertEqual(len(replay["order"]), 12)
        self.assertEqual(replay, json.loads(json.dumps(replay)))
        self.assertEqual(tab["table59b"][3]["ci95"]["low"], 100.0)
        self.assertEqual(tab["table62"][0]["ci95"]["direction"], "includes_zero")
        tab["table62"][0]["rounds"].pop()
        with self.assertRaises(ValueError):
            score.intervals(cfg, spec, y, pred, v, tab)
        with self.assertRaises(ValueError):
            score.sample(dict(spec, seed=1))

    def test_figure_subset(self):
        state = dict(
            codes=["101", "101", "100", "100", "001", "000"],
            counts={"101": 2, "100": 2},
        )
        g = score.cases._subset(state, np.array([0, 1, 0, 1, 0, 1]), np.zeros(6))
        self.assertEqual(g["matrix"], [[1, 1], [1, 1]])
        self.assertEqual(g["members"], [0, 1, 2, 3])

    def test_exact_tie_and_population(self):
        from utils.experiment.formal_join import choose

        # The binary64 midpoint is rounded toward the later clip.
        left = -1.0
        right = float(np.nextafter(left, -2.0))
        self.assertEqual((left + right) / 2, left)
        rows = [
            dict(delta=left, video=2, anchor=1),
            dict(delta=right, video=1, anchor=2),
        ]

        def group(c, d, both):
            return dict(
                condition=c,
                draw=d,
                links=rows,
                counts={
                    k: dict(lower=n, selected_indices=list(range(n)))
                    for k, n in (("corrected", 2), ("still_wrong", int(both)))
                },
            )

        groups = [group("C5", 1, False), group("C6", 2, True), group("C6", 1, True)]
        chosen = choose(groups)
        self.assertEqual(chosen["corrected"]["condition"], "C6")
        self.assertEqual(chosen["corrected"]["draw"], 1)
        self.assertEqual(chosen["corrected"]["video"], 1)
        self.assertEqual(chosen["still_wrong"]["video"], 2)
        self.assertIsNone(choose(groups[:1])["still_wrong"])

    def test_reimport_bound_to_archive(self):
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            src = root / "transfer.tar.gz"
            item = tarfile.TarInfo(tr.REAL + "/inference/identity.json")
            item.size = 2
            with tarfile.open(src, "w:gz") as archive:
                archive.addfile(item, io.BytesIO(b"{}"))
            dest = root / "t4"
            pin = sha(src)
            tr.unpack(src, pin, dest)
            tr.verify_archive(src, pin, dest)
            f = dest / item.name
            f.chmod(0o600)
            f.write_bytes(b"[]")
            with self.assertRaises(ValueError):
                tr.verify_archive(src, pin, dest)
