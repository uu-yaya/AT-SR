"""变更核对。手列八种预测，不启动评分入口。"""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import os
import sys

from utils.io import read, sha
from utils.experiment import presentation as view, presentation_impact as impact
from utils.experiment import recognition_contract as rc
from utils.experiment.inputs.build import fingerprint as fp
from utils.experiment.presentation_catalog import catalog
from utils.experiment.presentation_extensions import BASE, CONDITIONS, FLIPS, release
from utils.experiment.scoring import presentation_flips as flips
from utils.experiment.scoring.presentation_flips_plot import signed, verify

SPEC = Path(__file__).resolve().parents[1] / "experiments/examples/presentation-c5-flips.json"


class Extension(unittest.TestCase):
    def setUp(self):
        self.spec = read(SPEC)
        self.row = self.spec["additions"][0]

    def test_reorder_renumber_disable_and_restore(self):
        base = catalog()
        merged, info = release(self.spec)
        self.assertEqual(len(merged), 38)
        self.assertEqual(fp(base), info["base_sha256"])
        self.assertEqual({k: merged[k] for k in base}, base)
        fig, tab = "threshold-transfer", "threshold-policies"
        self.spec.update(order=[tab, fig], numbers={FLIPS: "X", fig: "D3", tab: "D3"})
        new, _ = release(self.spec)
        self.assertEqual(list(new)[:2], [tab, fig])
        self.assertEqual(new[FLIPS]["reference"], "fig:c5-flips")
        self.assertEqual(new[fig]["kind"], "图")
        self.assertEqual(new[tab]["kind"], "表")
        self.spec.update(order=[], disabled=[FLIPS], numbers={})
        restored, info = release(self.spec)
        self.assertEqual(list(restored), list(base))
        self.assertEqual(info["active_sha256"], fp(base))
        self.assertEqual(release({})[0], base)
        self.assertEqual(release(read(SPEC))[0], merged)
        with TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(view.export(root, "all", extension_spec=self.spec)["selected"], 37)
            with self.assertRaises(ValueError):
                view.export(root, FLIPS, extension_spec=self.spec)

    def test_reject_duplicate_replacement_wrong_version(self):
        for changes in (
            dict(additions=[self.row, self.row]),
            dict(additions=[catalog()[BASE]]),
            dict(additions=[dict(self.row, formal=True)]),
            dict(additions=[dict(self.row, source="other")]),
            dict(order=[BASE, BASE]),
            dict(disabled=[BASE]),
            dict(schema="v2"),
            dict(base_sha256="0" * 64),
        ):
            with self.subTest(fields=list(changes)), self.assertRaises(ValueError):
                release(dict(self.spec, **changes))

    def test_selection_and_freeze_are_distinct(self):
        rule = self.row["analysis"]
        for bad in (
            dict(seen=[BASE]),
            dict(population=["C5"]),
            dict(grouping="new"),
            dict(freeze_claim=True),
            dict(proposed_at="2026-01-01"),
            dict(selection="best-net"),
        ):
            self.row["analysis"] = dict(rule, **bad)
            with self.assertRaises(ValueError):
                release(self.spec)
        self.row.update(design="事后探索", analysis=dict(rule, seen=[BASE], selection="best-net"))
        self.assertEqual(release(self.spec)[0][FLIPS]["design"], "事后探索")
        rows = [dict(condition=c, net=0) for c in CONDITIONS for _ in range(3)]
        self.assertEqual(flips.screening(rows, "best-net")["tied"], CONDITIONS)
        rows[0]["net"] = 1
        self.assertFalse(flips.screening(rows, "fixed-c5")["screened"])
        with self.assertRaisesRegex(ValueError, "最高组"):
            flips.screening(rows, "best-net")


def hand_rows():
    codes = ["111", "110", "101", "100", "011", "010", "001", "000"]
    roster = [(rc.SPLIT, 2, i) for i in range(8)]
    data = dict(
        schema="atsr.presentation.prediction-states.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        split=rc.SPLIT,
        unit="clip",
        conditions=CONDITIONS,
        draws=[1, 2, 3],
        roster=roster,
        members=[fp(r) for r in roster],
        labels=[0] * 8,
        assignment=list(range(8)),
        classes=list(rc.CLASSES),
        code_order=codes,
        excluded=[],
        pieces={},
        cases={},
        table59a={},
        table60=[],
    )
    for name, p in rc.expand(["60"]).items():
        bit = {rc.CLEAN: 0, rc.RAW: 1, rc.FULL: 2}[p["method"]]
        ids = []
        for i, code in enumerate(codes):
            ident = fp([name, i])
            idx = int(code[bit] == "0")
            data["cases"][ident] = dict(
                input=ident,
                file=ident,
                call=ident,
                method=p["method"],
                prediction=idx,
                scores=[float(j == idx) for j in range(8)],
            )
            ids.append(ident)
        data["pieces"][name] = ids
    for c in CONDITIONS:
        group = dict(condition=c, rounds=[], flip_indices=[])
        data["table59a"][c] = group
        for d in (1, 2, 3):
            group["rounds"].append(
                dict(
                    draw=d,
                    clean="Clean-Ref:C0",
                    raw=f"Unrepaired:{c}:{d}",
                    full=f"AT-SR:{c}:{d}",
                    full_minus_raw=dict(pf=2, nf=2, n=8, net=0, pp=0.0),
                )
            )
            group["flip_indices"].append(dict(draw=d, pf=[2, 6], nf=[1, 5]))
            rate = dict(numerator=1, denominator=2, rate=0.5, reason=None)
            data["table60"].append(
                dict(
                    condition=c,
                    draw=d,
                    codes=codes.copy(),
                    counts=dict.fromkeys(codes, 1),
                    pf=2,
                    nf=2,
                    n=8,
                    correct=[4, 4, 4],
                    introduced=rate,
                    recovered=rate,
                )
            )
    return data


class Members(unittest.TestCase):
    def test_nonzero_and_signed_zeros(self):
        for codes, delta in (
            (["101", "001", "010", "000"], 25),
            (["010", "110", "001", "011"], -25),
        ):
            row = flips.flips(dict(codes=codes, condition="C5", draw=1, n=4))
            self.assertEqual(row["pp"], delta)
        for v in (0, -1e-9, 1e-9):
            self.assertEqual(signed(v, 3), "0.000")
        self.assertEqual(signed(-1.5, 1), "−1.5")
        self.assertEqual(signed(1.5, 1), "+1.5")

    def test_swaps_members_order_labels_and_same_count(self):
        d = hand_rows()
        with (
            patch.object(rc, "tokens", return_value=d["members"]),
            patch.object(rc, "roster", return_value=d["roster"]),
        ):
            rows = flips.verify_members(d, 8)
            self.assertEqual(len(rows), 24)
            self.assertEqual(rows[12]["pf_indices"], [2, 6])
            for field, change in (
                ("members", lambda x: x["members"].reverse()),
                ("assignment", lambda x: x["assignment"].reverse()),
                ("draw", lambda x: x["table60"].reverse()),
                ("codes", lambda x: x["table60"][12]["codes"].reverse()),
                ("pf", lambda x: x["table59a"]["C5"]["flip_indices"][1]["pf"].reverse()),
                ("labels", lambda x: x["labels"].pop()),
                ("n", lambda x: x["table60"][4].update(n=7)),
                ("schema", lambda x: x.update(schema="v0")),
                ("formal", lambda x: x.update(formal=True)),
            ):
                bad = deepcopy(d)
                change(bad)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    flips.verify_members(bad, 8)
        d["source"] = dict(seal_sha256="0" * 64)
        a = (dict(detail_sha256=fp(d)), d, rows)
        self.assertTrue(impact.compare_tables(a, a)["reusable"])
        b = deepcopy(a)
        b[1]["source"]["seal_sha256"] = "1" * 64
        result = impact.compare_tables(a, b)
        self.assertTrue(result["same_counts"])
        self.assertEqual(result["differences"], ["source.seal_sha256"])
        self.assertFalse(result["reusable"])


class Changes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        entries, _ = release(read(SPEC))
        deps = impact.graph(entries)
        cls.items = {k: impact.trace(entries, deps, k) for k in impact.RULES}

    def test_style_denominator_and_filter(self):
        for typ in ("color", "precision", "number", "denominator", "filter", "grouping"):
            result = self.items[typ]
            self.assertEqual(result["affected"], [FLIPS])
            self.assertEqual(len(result["retained_items"]), 37)
            self.assertFalse(result["intervals"])
            self.assertEqual(
                "统计/" + FLIPS in result["paths"], typ in ("denominator", "filter", "grouping")
            )
        self.assertFalse(self.items["filter"]["freeze_reusable"])
        self.assertFalse(self.items["grouping"]["freeze_reusable"])

    def test_bootstrap_without_predictions(self):
        x = self.items["resampling"]
        self.assertEqual(len(x["intervals"]), 12)
        self.assertEqual(sum("recognition-controls" in k for k in x["intervals"]), 4)
        self.assertEqual(set(x["affected"]), {"recognition-controls", "recognition-ablation"})
        self.assertIn("统计/recognition-controls", x["retained"])
        self.assertFalse(any(k.startswith("预测/") for k in x["paths"]))

    def test_weighted_vs_common_input(self):
        w = self.items["weights"]
        c = self.items["common-input"]
        self.assertIn("C4-C13", w["paths"])
        self.assertIn("C13", w["retained"])
        for method in ("AT-SR", "Unrepaired"):
            for draw in (1, 2, 3):
                for stage in ("输入", "预测"):
                    name = f"{stage}/{method}:C13:{draw}"
                    self.assertIn(name, w["retained"])
                    self.assertNotIn(name, w["paths"])
                    self.assertIn(name, c["paths"])
        self.assertIn("预测/AT-SR:C4:2", w["paths"])
        for k in ("C13", "training-tail", "冻结依据", "预测/AT-SR:C13:2"):
            self.assertIn(k, c["paths"])

    def test_model_and_gate(self):
        model = self.items["model"]
        self.assertEqual(model["earliest"], "模型准入")
        self.assertIn("offset-states", model["retained_items"])
        self.assertIn("fill-overall", model["retained_items"])
        self.assertIn("BLCE", model["retained"])
        gate = self.items["scg"]
        for key in (
            "PAD",
            "BLCE",
            "structural-evidence",
            "全部写回",
            "预测/w/o SCG:C5:1",
            "预测/Unrepaired:C5:1",
        ):
            self.assertIn(key, gate["retained"])
        for key in ("writeback", "OFMR", "RMFM", "预测/AT-SR:C5:1"):
            self.assertIn(key, gate["paths"])
        self.assertEqual(len(gate["intervals"]), 12)

    def test_no_proof_without_source(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            impact.preview(out, "impact", change=["model"])
            self.assertFalse(read(out / "impact.json")["automatic_recompute"])
            with self.assertRaises(ValueError):
                impact.preview(out, "impact", receipt="missing")
            with self.assertRaises(ValueError):
                impact.preview(out, "impact", change=["bad"])


@unittest.skipUnless(
    all(os.getenv(k) for k in ("ATSR_FONT_DIR", "ATSR_TABLE60", "ATSR_TABLE60_SHA256")),
    "需明确提供 P7 表 60 合成签收、独立摘要与字体",
)
class SignedTable(unittest.TestCase):
    def test_style_only_and_rollback(self):
        path = Path(os.environ["ATSR_TABLE60"])
        pin = os.environ["ATSR_TABLE60_SHA256"]
        original = [path, path.parent / "index.json", path.parent / BASE / "detail.json"]
        before = [sha(p) for p in original]
        calls = []

        def watch(frame, event, arg):
            if event != "call" or frame.f_code.co_name == "<module>":
                return
            name = frame.f_globals.get("__name__", "").removeprefix("utils.experiment.")
            if name.startswith(
                ("predict.", "training.", "repair.", "scoring.", "recognition_execution")
            ) and not name.startswith("scoring.presentation_"):
                calls.append((name, frame.f_code.co_name))

        with TemporaryDirectory() as d:
            parent = Path(d)
            dirs = []
            for i, changes in enumerate(({}, dict(pf="#013A79"), dict(precision=4), {})):
                spec = read(SPEC)
                spec["additions"][0]["style"].update(changes)
                root = parent / str(i)
                root.mkdir()
                previous = sys.getprofile()
                sys.setprofile(watch)
                try:
                    result = view.export(root, FLIPS, path, pin, extension_spec=spec)
                finally:
                    sys.setprofile(previous)
                self.assertFalse(result["blocked"])
                dirs.append(root / FLIPS)
            self.assertEqual(calls, [])
            for other in dirs[1:3]:
                for key in ("rounds", "assignment", "members", "source"):
                    self.assertEqual(
                        read(dirs[0] / "detail.json")[key], read(other / "detail.json")[key]
                    )
                self.assertNotEqual(sha(dirs[0] / "figure.svg"), sha(other / "figure.svg"))
            for p in dirs[0].iterdir():
                self.assertEqual(sha(p), sha(dirs[-1] / p.name))
            bad = parent / "bad.svg"
            bad.write_text(
                (dirs[0] / "figure.svg").read_text().replace('id="pf-0"', 'id="removed"')
            )
            with self.assertRaises((KeyError, ValueError)):
                verify(bad, read(dirs[0] / "visible.json"))
        self.assertEqual(before, [sha(p) for p in original])
