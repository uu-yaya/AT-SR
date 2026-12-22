"""P7 V01 工程核验。使用手算整数和小型合成片段，不加载模型或运行 P6。"""

from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from utils.io import read, save, sha
from utils.experiment import presentation as view, presentation_catalog as registry
from utils.experiment import recognition_contract as rc
from utils.experiment.inputs.build import fingerprint
from utils.experiment.inputs.manifests import content
from utils.experiment.scoring import presentation_59a as main, presentation_archive as archive


class Catalog(unittest.TestCase):
    def test_groups_and_colliding_numbers(self):
        entries = registry.catalog()
        rows = registry.select(entries, "all")
        self.assertEqual(len(rows), 37)
        self.assertEqual(
            Counter(r["group"] for r in rows), dict(zip("ABCDEF", [3, 4, 7, 12, 4, 7]))
        )
        self.assertEqual(
            Counter(r["location"] + r["kind"] for r in rows),
            {"正文图": 12, "正文表": 10, "附录图": 5, "附录表": 10},
        )
        for work, a, b in (
            ("D3", "threshold-transfer", "threshold-policies"),
            ("D7-1", "offset-states", "gate-thresholds"),
        ):
            with self.assertRaises(ValueError):
                registry.select(entries, work)
            for uid in (a, b):
                row = entries[uid]
                self.assertEqual(registry.select(entries, row["locator"]), [row])
            self.assertNotEqual(entries[a]["reference"], entries[b]["reference"])

    def test_extend_or_renumber_without_rewriting(self):
        base = registry.catalog()
        row = base["prediction-states"]
        new = dict(row, id="c5-flips", kind="图", work_number="new", design="派生展示")
        updated = registry.catalog([new], numbers={"recognition-main": "1"})
        self.assertEqual(len(updated), 38)
        self.assertEqual(fingerprint(base), fingerprint(registry.catalog()))
        self.assertEqual(
            updated["recognition-main"], dict(base["recognition-main"], display_number="1")
        )
        for bad in (row, dict(new, source=" "), dict(new, dependencies=[]), dict(new, id="all")):
            with self.assertRaises(ValueError):
                registry.catalog([bad])

    def test_no_archive_for_local_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            result = view.export(out, "fill-overall")
            self.assertFalse(result["exported"])
            self.assertEqual(read(out / "index.json")["items"][0]["stage"], "P4")
            self.assertEqual(view.export(out, "all")["selected"], 37)
            with self.assertRaises(ValueError):
                view.export(out, "recognition-main", receipt=out / "verification.json")


class Evidence(unittest.TestCase):
    def test_receipt_requires_independent_pin_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "verification.json"
            run = dict(
                schema="atsr.mpgcn.verify.v1",
                scope="synthetic",
                entry=archive.DEDICATED,
                mode="Verify",
                formal=False,
                formal_eligible=False,
                ok=True,
                forward_calls=0,
            )
            save(path, run)
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                archive.open_archive(path, "0" * 64)
            for fields in [
                dict(mode="Formal"),
                dict(ok=False),
                dict(scope="real"),
                dict(formal=True),
                dict(formal_eligible=True),
                dict(forward_calls=1),
            ]:
                save(path, run | fields)
                with self.assertRaisesRegex(ValueError, "Verify"):
                    archive.open_archive(path, sha(path))
            path.write_text('{"ok":true,"ok":false}')
            with self.assertRaisesRegex(ValueError, "重复"):
                archive.document(path, sha(path))

    def test_order_and_activated_labels(self):
        tokens = ("A", "B")
        scores = [1.0, 0.0] + [0.0] * 6
        labels = [0, 1]
        data = dict(
            source=dict(entry=archive.MATRIX),
            pieces={"k": ["x", "y"]},
            cases={k: dict(scores=scores) for k in ("x", "y")},
            assignment=[0, 1],
            labels=labels,
        )
        rows = [main.member(k, scores, y) for k, y in zip(("x", "y"), labels)]
        with patch.object(rc, "tokens", return_value=tokens):
            for changed in [
                rows[::-1],
                [dict(rows[0], case="y"), rows[1]],
                [rows[0], dict(rows[1], label=0)],
                [dict(rows[0], prediction=False), rows[1]],
            ]:
                with self.assertRaisesRegex(ValueError, "成员"):
                    main.predictions(dict(records=dict(k=changed)), data)
            data["source"]["entry"] = archive.DEDICATED
            with self.assertRaisesRegex(ValueError, "匿名成员"):
                main.predictions(dict(records=dict(k={"A": rows[0], "C": rows[1]})), data)

    def test_npz_checks_all_classes_even_if_winner_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "case.npz"
            fields = {n: np.asarray(0) for n in archive.OBSERVABLE}
            scores = np.arange(8, dtype=np.float32)
            features = np.zeros(3, np.float32)
            np.savez(path, **fields, logits=scores, features=features)
            row = dict(
                file=sha(path),
                prediction=7,
                scores=scores.tolist(),
                tensor=content(features),
                input=fingerprint(
                    {k: 0 if k == "anchor" else content(v) for k, v in fields.items()}
                ),
            )
            archive.check_npz(path, row)
            scores[3] = 1.0
            np.savez(path, **fields, logits=scores, features=features)
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                archive.check_npz(path, row)
            with self.assertRaisesRegex(ValueError, "八类"):
                archive.check_npz(path, dict(row, file=sha(path)))

    def test_table_flips_and_exact_member_indices(self):
        counts, idx = main.flips(np.array([0, 1, 2, 3, 4]), [3, 1, 0, 0, 4], [0, 2, 2, 1, 4])
        self.assertEqual(idx, dict(pf=[0, 2], nf=[1], wrong_to_wrong=[3]))
        self.assertEqual((counts["net"], counts["pp"]), (1, 20.0))

    def test_c4_less_c13_is_member_paired(self):
        preds = {
            "Unrepaired:C13:1": [0, 1, 2, 0],
            "Unrepaired:C4:1": [1, 0, 2, 3],
            "AT-SR:C13:1": [1, 1, 2, 3],
            "AT-SR:C4:1": [0, 1, 2, 3],
        }
        row = dict(
            draw=1,
            n=4,
            raw_net=-1,
            full_net=1,
            delta_net=2,
            raw_pp=-25.0,
            full_pp=25.0,
            delta_pp=50.0,
            abs_raw_pp=25.0,
            abs_full_pp=25.0,
            abs_change_pp=0.0,
        )
        original = dict(
            direction="C4-C13",
            rounds=[row],
            abs_mean_raw_pp=25.0,
            abs_mean_full_pp=25.0,
            summary={k: dict(n=1, mean=v, sd=None) for k, v in row.items() if k.endswith("_pp")},
        )
        result = main.sampling([1], np.arange(4), preds, original)
        self.assertEqual(result["paired"][0]["raw"]["indices"]["nf"], [0, 1])
        self.assertEqual(result["paired"][0]["full"]["indices"]["pf"], [0])
        with self.assertRaises(ValueError):
            main.sampling([1], np.arange(4), preds, dict(original, direction="C13-C4"))


def example():
    # 片段计数 2/6 → 3/6 的差为 16.667 pp。三轮净翻转依次 0、1、2。
    table = {}
    for c in view.NAMES:
        one = c == "C0"
        rounds = [dict(clean="ref", raw="ref", full="ref", full_minus_raw=dict(pf=0, nf=0, n=6))]
        if not one:
            rounds = [
                dict(clean="ref", raw="ref", full=f"b{i}", full_minus_raw=dict(pf=i, nf=0, n=6))
                for i in range(3)
            ]
        summary = dict(
            clean=dict(mca=dict(mean=1 / 3, sd=None)),
            raw=dict(mca=dict(mean=1 / 3, sd=None if one else 0.0)),
            full=dict(mca=dict(mean=1 / 3 if one else 1 / 2, sd=None if one else 1 / 6)),
            full_minus_raw_pp=dict(mean=0.0 if one else 100 / 6, sd=None if one else 100 / 6),
        )
        table[c] = dict(rounds=rounds, summary=summary)
    return dict(
        order=list(view.NAMES),
        table59a=table,
        roster=list(range(6)),
        metrics={
            name: dict(n=6, correct=n) for name, n in zip(["ref", "b0", "b1", "b2"], [2, 2, 3, 4])
        },
    )


class NativeTable(unittest.TestCase):
    def test_signed_rounds_cancel_only_at_display(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                stats = main.aggregate([sign * 100 * i / 1337 for i in (1, 4, -5)])
                self.assertGreater(sign * stats["mean"], 0)
                self.assertEqual(view.number(stats["mean"], stats["sd"], True), "0.000 ± 0.343")
                self.assertEqual(view.number(sign * 0.00049, None, True), "0.000")
                self.assertEqual(
                    view.number(sign * 0.00051, None, True),
                    "+0.001" if sign > 0 else "−0.001",
                )

    def test_independent_cell_readback(self):
        data = example()
        cap = view.caption(6)
        tex = view.render(data, cap)
        cells = view.check_table(data, tex, cap)
        self.assertEqual(cells["C0"]["full_minus_raw_pp"]["displayed"], "0.000")
        self.assertEqual(cells["C2"]["full_minus_raw_pp"]["displayed"], r"+16.667 ± 16.667")
        self.assertEqual(view.number(-100 / 6, None, True), "−16.667")
        for c in view.NAMES:
            self.assertEqual(cells[c]["clean"]["n"], 1)
        self.assertEqual(tex.count(r"\toprule"), 1)
        self.assertLess(tex.index(r"\ref"), tex.index(r"\caption"))
        self.assertLess(tex.index(r"\caption"), tex.index(r"\toprule"))
        self.assertIn(r"\caption*{Table~\thetable\quad " + cap["en"] + "}", tex)
        self.assertEqual(tex.count(r"\caption{"), 1)
        self.assertIn("合成演示", tex)
        self.assertNotIn("复用", tex)
        self.assertNotIn("59(a)", tex)

    def test_changed_display_or_denominator(self):
        data = example()
        cap = view.caption(6)
        tex = view.render(data, cap)
        for old, new in (
            ("+16.667", "+16.666"),
            ("pp", "%"),
            ("合成演示", "正式"),
            ("Clean-Ref", "Unrepaired"),
        ):
            with self.assertRaises(ValueError):
                view.check_table(data, tex.replace(old, new, 1), cap)
        data["metrics"]["ref"]["n"] = 7
        with self.assertRaisesRegex(ValueError, "分母"):
            view.check_table(data, tex, cap)
        data["metrics"]["ref"].update(n=6, correct=3)
        with self.assertRaisesRegex(ValueError, "读数"):
            view.check_table(data, tex, cap)
