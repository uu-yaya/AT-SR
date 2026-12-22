"""表 59(a) 仅用合成输入。"""

import copy
import unittest
from unittest.mock import patch

from utils.experiment import recognition_table as spec
from utils.experiment.inputs import recognition_cases as cases


from utils.experiment.scoring import recognition_pairing


class Templates(unittest.TestCase):
    def test_all(self):
        inputs, binding = cases.generate(spec.conditions(None))
        self.assertEqual(len(spec.pieces(binding["conditions"])), 50)
        self.assertEqual(len(binding["windows"]), 25)
        self.assertEqual(len(spec.members()), 1337)
        self.assertEqual(recognition_pairing.audit(inputs, binding)["pairs"], 3 * 1337)

    def test_uniform_independent(self):
        with patch.object(cases, "weights", side_effect=AssertionError):
            x, d = cases.generate(["C13"])
            self.assertNotIn("weights", d)
            recognition_pairing.audit(x, d)

    def test_reject_shared_point_exchange(self):
        x, d = cases.generate(["C4", "C5", "C13"])
        corrupt = copy.deepcopy(d)
        corrupt["windows"]["C4/1"][0]["direction_id"] = d["windows"]["C13/1"][0][
            "direction_id"
        ]
        with self.assertRaises(ValueError):
            recognition_pairing.audit(x, corrupt)

    def test_pf_nf(self):
        from utils.experiment.scoring import recognition_59a as score

        self.assertEqual(score.compare([0, 1, 1], [1, 0, 2], [1, 0, 0])["net"], 2)

    def test_source_consistency(self):
        from utils.experiment.inputs.build import fingerprint

        x, b = cases.generate(["C13"])

        def replace(entries, k, edit):
            r = entries.pop(k)
            edit(r)
            ident = fingerprint(r)
            entries[ident] = dict(r, **{field: ident})
            return ident

        for what, mutate in (
            ("window", lambda r: r.update(weights=[])),
            ("off_id", lambda r: r.update(synthetic=False)),
            ("direction_id", lambda r: r.update(weight_sha256="0" * 64)),
            ("direction_id", lambda r: r.update(synthetic=False)),
            ("off_id", lambda r: r.update(available=0)),
            ("off_id", lambda r: r["selected_by_joint"].reverse()),
            ("off_id", lambda r: r["attempts"][0]["conditional"].reverse()),
        ):
            d = copy.deepcopy(b)
            row = d["windows"]["C13/1"][0]
            for field in ("off_id", "direction_id"):
                if field == what or what == "off_id":
                    entries = d["records"][field]
                    entries[row[field]].pop(field)
                    row[field] = replace(
                        entries,
                        row[field],
                        mutate
                        if field == what
                        else lambda r: r.update(off_id=row["off_id"]),
                    )
            if what == "window":
                mutate(row)
            with self.subTest(what=what, edit=mutate), self.assertRaises(ValueError):
                recognition_pairing.audit(x, d)

    def test_full_stages(self):
        from utils.experiment.predict import recognition_table as p
        from utils.experiment import recognition_evidence as e
        import numpy as np

        x = cases.template("gap")
        good = p.build(p.rc.FULL, x)
        for field in ("pad_score", "pad_pre_score", "pad_peak", "pad_can"):

            def corrupt(root):
                d = e.p4.unpack(good, "trace_")
                a = d[field] = d[field].copy()
                a.flat[0] = not a.flat[0] if a.dtype == bool else 123
                return d

            with (
                self.subTest(field=field),
                patch.object(p.ofmr_upstream, "compute", corrupt),
                self.assertRaises(ValueError),
            ):
                p.build(p.rc.FULL, x)
        a = good["pre"]
        original = a.astype(np.float32)
        a[2, 1, 19, 17, 0] += 0.000003
        self.assertTrue(np.array_equal(a.astype(np.float32), original))
        with self.assertRaises(ValueError):
            e.inspect(p.rc.FULL, dict(good, logits=np.zeros(8, np.float32)))

    def test_blind_operation_and_storage(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import numpy as np
        from utils.experiment.predict import recognition_table as p
        from utils.experiment.predict import recognition_io as io

        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            private = root / "binding.json"
            private.write_bytes(b"{}")
            first = root / "first.npz"
            other = root / "raw.npz"

            def store(*args, **kw):
                for path in (private, first):
                    with self.assertRaises(PermissionError):
                        path.read_bytes()

            with io.session():
                with io.output(first):
                    spec.store(first, dict(x=np.zeros(1)))
            with self.assertRaises(PermissionError), io.session():
                with io.output(other), patch.object(np, "savez_compressed", store):
                    np.savez_compressed(other, x=np.zeros(1))
            for name in ("run_group", "infer", "build"):
                with (
                    self.subTest(step=name),
                    self.assertRaises(PermissionError),
                    io.session(),
                ):
                    with patch.object(p, name, side_effect=private.read_bytes):
                        getattr(p, name)()
            self.assertEqual(private.read_bytes(), b"{}")

    def test_positions_before_indexing(self):
        a = recognition_pairing
        _, b = cases.generate(["C13"])
        row = b["windows"]["C13/1"][0]
        for field, lookup in (
            ("miss_id", lambda r: r["added"]),
            ("off_id", lambda r: r["points"]),
            ("off_id", lambda r: r["attempts"][0]["order"]),
            ("direction_id", lambda r: [x["point"] for x in r["points"]]),
        ):
            record = b["records"][field][
                row["screening"][0] if field == "miss_id" else row[field]
            ]
            for j, wrong in [
                (0, -12),
                (1, -1),
                (2, -9),
                (0, 12),
                (1, 17),
                (2, 20),
                (0, False),
                (1, 1.0),
            ]:
                damaged = copy.deepcopy(record)
                lookup(damaged)[0][j] = wrong
                with (
                    self.subTest(key=field, axis=j, value=wrong),
                    self.assertRaises(ValueError),
                ):
                    a.layout(field, damaged)
        for t in (0, 1, 18, 19):
            a.point_coordinates([[0, 16, t]], offset=False)
            with self.assertRaises(ValueError):
                a.point_coordinates([[0, 16, t]], offset=True)

    def test_nonzero_contrasts(self):
        from utils.experiment.scoring import recognition_59a as score
        from utils.experiment import recognition_contract as rc

        labels = list(range(8))
        pred = {rc.name(rc.CLEAN, "C0", None): labels}
        for c, counts in (
            ("C4", [(4, 5), (7, 6), (5, 7)]),
            ("C13", [(6, 5), (5, 7), (5, 6)]),
        ):
            for draw, pair in enumerate(counts, 1):
                for method, n in zip((rc.RAW, rc.FULL), pair, strict=True):
                    pred[rc.name(method, c, draw)] = [
                        i if i < n else (i + 1) % 8 for i in labels
                    ]
        metrics = {name: score.measures(labels, p) for name, p in pred.items()}
        table = {c: score.row(c, labels, pred, metrics) for c in ("C4", "C13")}
        result = score.sampling_compare(table)
        self.assertEqual([r["raw_pp"] for r in result["rounds"]], [-25, 25, 0])
        self.assertEqual([r["full_pp"] for r in result["rounds"]], [0, -12.5, 12.5])
        self.assertEqual([r["delta_pp"] for r in result["rounds"]], [25, -37.5, 12.5])
        self.assertEqual(result["summary"]["raw_pp"]["sd"], 25)
        self.assertEqual(result["summary"]["abs_raw_pp"]["mean"], 50 / 3)
        self.assertEqual(result["abs_mean_raw_pp"], 0)
        self.assertEqual(table["C4"]["rounds"][1]["full_minus_raw"]["nf"], 1)
        self.assertEqual(table["C4"]["rounds"][2]["full_minus_raw"]["pf"], 2)
        self.assertIsNone(score.measures([0], [0])["mpca"])

    def test_seal_reuse_and_faults(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        import torch
        from utils.experiment.predict import recognition_table as pred
        from utils.experiment.scoring import recognition_59a as scoring

        # 仅用于快速检查封存与复用。作者网络的完整合成前向由三个公开入口另验。
        class Probe(torch.nn.Module):
            def forward(self, x):
                y = x.mean((1, 2, 3, 4, 5))
                return y[:, None] + torch.arange(8), None

        with (
            TemporaryDirectory() as tmp,
            patch.object(cases, "admission"),
            patch.object(pred.blind, "initialize", side_effect=lambda: Probe().eval()),
        ):
            root = Path(tmp).resolve()

            def folder(name):
                path = root / name
                path.mkdir()
                return path

            b = cases.prepare(
                None,
                admission_sha256="a" * 64,
                identity=None,
                identity_sha256="b" * 64,
                condition=["C0"],
                fixture_weights=None,
                out=folder("prep"),
            )
            g = Path(b["grant"])
            pin = b["grant_sha256"]

            def run(name, old=None):
                return pred.predict(
                    g,
                    grant_sha256=pin,
                    previous=None if old is None else Path(old["seal"]),
                    previous_sha256=None if old is None else old["seal_sha256"],
                    out=folder(name),
                )

            y = run("first")
            seal = Path(y["seal"])
            d = json.loads(seal.read_bytes())
            self.assertEqual((y["calls"], y["members"]), (2, 2674))
            with (
                patch.object(pred, "build", side_effect=AssertionError),
                patch.object(pred.blind, "initialize", side_effect=AssertionError),
            ):
                hit = run("reuse", y)
                self.assertEqual((hit["calls"], hit["reused"]), (0, 8))

                def replay(name):
                    return scoring.score(
                        seal,
                        seal_sha256=y["seal_sha256"],
                        grant_sha256=pin,
                        binding=Path(b["binding"]),
                        out=folder(name),
                    )

                ok = replay("ok")
                self.assertEqual(ok["forward_calls"], 0)
                report = json.loads(Path(ok["report"]).read_bytes())
                c0 = report["table59a"]["C0"]
                self.assertIsNone(c0["summary"]["full_minus_raw_pp"]["sd"])
                self.assertEqual(c0["rounds"][0]["raw"], c0["rounds"][0]["clean"])
                ids = d["computed"]
                last = seal.parent / (ids[-1] + ".npz")
                good = last.read_bytes()
                last.write_bytes((seal.parent / (ids[-2] + ".npz")).read_bytes())
                with (
                    patch.object(scoring, "join", side_effect=AssertionError),
                    self.assertRaises(ValueError),
                ):
                    replay("swapped")
                with self.assertRaises(ValueError):
                    run("stale", y)
                last.write_bytes(good)
                self.assertEqual(
                    replay("restored")["report_sha256"], ok["report_sha256"]
                )
            for field in ("mode", "members", "assignment"):
                bad = copy.deepcopy(d)
                if field == "mode":
                    bad["ticket"][field] = "Formal"
                else:
                    bad["ticket"][field][:2] = bad["ticket"][field][:2][::-1]
                with self.assertRaises(ValueError):
                    pred.ev.header(bad, d["version"])
