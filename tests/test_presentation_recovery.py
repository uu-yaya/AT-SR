"""图表核验只使用手算点及显式指定的 P4 合成 Verify 副本。"""

from copy import deepcopy
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

from utils.io import read, save, sha
from utils.experiment.scoring import presentation_recovery as rec
from utils.experiment.scoring import presentation_recovery_tables as table


def fill(a, b, category, *, moved=(True, False)):
    return dict(
        index=0,
        t=1,
        frame=91,
        joint=0,
        slot=0,
        reference=[0, 0],
        A=[a, 0],
        B=[b, 0],
        written=True,
        endpoints=[0, 2],
        weights=[0.5, 0.5],
        moved=list(moved),
        modified=any(moved),
        changed=abs(a - b) > 1e-6,
        scale_a=1.0,
        scale_b=1.0,
        conflict=False,
        error_a=float(a),
        error_b=float(b),
        delta=float(b - a),
        category=category,
    )


def endpoint(index, t, state):
    detected = state != "missed"
    changed = state == "modified"
    return dict(
        index=index,
        slot=0,
        t=t,
        frame=90 + t,
        joint=0,
        state=state,
        links=[0],
        reference=[0, 0],
        xin=[10, 0],
        xoff=[0, 0] if changed else [10, 0],
        scale=10,
        detected=detected,
        accepted=changed,
        changed=changed,
        input_error=1.0,
        output_error=0.0 if changed else 1.0,
    )


def gap(t, left, right, links):
    return dict(
        gap_index=t,
        slot=0,
        joint=0,
        t=t,
        frame=90 + t,
        left=left,
        right=right,
        offset_indices=links,
    )


def sample():
    return dict(
        condition="C7",
        draw=1,
        anchor=100,
        token="a",
        comparison=None,
        pad_endpoints=[],
        endpoints=[endpoint(0, 0, "modified"), endpoint(2, 2, "missed")],
        missing=[gap(1, 0, 2, [0, 2])],
    )


class Filling(unittest.TestCase):
    def test_cancellation_invalid_scale_and_unchanged(self):
        cancel = fill(3, 3, "same", moved=(True, True))
        invalid = fill(1, 1, None)
        invalid.update(
            scale_a=None, scale_b=None, error_a=None, error_b=None, delta=None
        )
        no_fill = dict(invalid, A=None, B=None, written=False, modified=False)
        pts = [
            fill(2, 0, "lower"),
            fill(0, 1, "higher"),
            cancel,
            fill(0, 0, None, moved=(False, False)),
            invalid,
            no_fill,
        ]
        points = [rec.fill_point(p, "C5") for p in pts]
        r = rec.fill_round(points)
        self.assertEqual(
            [p["exclusion"] for p in points[-2:]], ["invalid_scale", "not_filled"]
        )
        self.assertEqual((r["missing"], r["common"], r["common_invalid"]), (6, 5, 1))
        self.assertEqual((r["local"], r["local_valid"], r["changed"]), (4, 3, 2))
        self.assertEqual((r["nme_a"], r["nme_b"], r["delta"]), (5 / 4, 4 / 4, -1 / 4))
        self.assertEqual((r["share"], r["local_delta"]), (4 / 5, -1 / 3))
        self.assertEqual(r["classes"], dict(lower=1, same=1, higher=1))

    def test_threshold_and_single_side(self):
        for a, b, c in [(0, 1e-6, "same"), (1e-6, 0, "same"), (0, 1.01e-6, "higher")]:
            p = fill(a, b, c)
            p.update(endpoints=[0, -1], weights=[1.0, 0.0])
            self.assertEqual(rec.fill_point(p, "C7")["category"], c)
        for edits in (
            dict(A=None),
            dict(scale_b=None),
            dict(scale_a=5),
            dict(written=1),
            dict(weights=[0.3, 0.7]),
            dict(moved=[True, True, False]),
            dict(delta=2.0),
        ):
            with (
                self.subTest(edits=edits),
                self.assertRaisesRegex(ValueError, "C7 点 0"),
            ):
                rec.fill_point(fill(2, 0, "lower") | edits, "C7")

    def test_empty_is_not_zero_and_rounds_are_equally_weighted(self):
        no_local = rec.fill_round([fill(0, 0, None, moved=(False, False))])
        empty = rec.fill_round([])
        self.assertEqual(no_local["share"], 0)
        self.assertIsNone(no_local["local_delta"])
        self.assertIsNone(empty["share"])
        decrease = rec.fill_round([fill(2, 0, "lower")])
        increase = rec.fill_round([fill(0, 1, "higher")] * 3)
        rows = [dict(r, draw=d) for d, r in enumerate([decrease, increase, empty], 1)]
        summary = rec.fill_summary("C5", rows)
        self.assertEqual(summary["delta"]["draws"], [1, 2])
        self.assertEqual(summary["delta"]["mean"], -0.5)
        self.assertAlmostEqual(summary["delta"]["sd"], 3 / (2**0.5))
        self.assertEqual(summary["H8"], "lower")
        self.assertEqual(table.number(-0.0001, 3, True), "0.000")
        self.assertEqual(table.number(0.003, 3, True), "+0.003")


class Endpoints(unittest.TestCase):
    def test_two_ends_one_missing_gap_and_unrecovered(self):
        m = sample()
        paired = dict(points=[dict(fill(1, 1, None), index=1, written=False)])
        row = rec.endpoint_clip(m, "C7", paired)
        r = rec.endpoint_round([row])
        self.assertEqual(
            (r["n"], r["associated"], r["input_nme"], r["output_nme"]), (2, 1, 1, 0.5)
        )
        self.assertEqual((r["detection_rate"], r["modification_rate"]), (0.5, 0.5))
        linked = rec.linked_recovery("C7", 1, [row], r, True)
        self.assertEqual(
            (linked["missed"], linked["detected_unchanged"], linked["not_recovered"]),
            (1, 0, 1),
        )
        alone = rec.endpoint_clip(m, "C7")
        self.assertIsNone(
            rec.linked_recovery("C7", 1, [alone], r, False)["not_recovered"]
        )
        self.assertEqual(rec.endpoint_round([alone]), r)

    def test_one_endpoint_multiple_gaps_and_empty(self):
        e = dict(endpoint(2, 2, "detected_unchanged"), links=[0, 1])
        m = dict(
            sample(), endpoints=[e], missing=[gap(0, -1, 2, [2]), gap(1, -1, 2, [2])]
        )
        row = rec.endpoint_round([rec.endpoint_clip(m, "C7")])
        self.assertEqual(
            (row["associated"], row["n"], row["detected_unchanged"]), (2, 1, 1)
        )
        no_end = rec.endpoint_clip(
            dict(m, endpoints=[], missing=[gap(0, -1, 2, [])]), "C7"
        )
        empty = rec.endpoint_round([no_end])
        self.assertIsNone(empty["detection_rate"])
        self.assertEqual((empty["n"], empty["associated"]), (0, 0))
        result = rec.endpoint_summary("C7", [dict(row, draw=1), dict(empty, draw=2)])
        self.assertEqual(result["input_nme"]["status"], "single")
        self.assertIsNone(result["input_nme"]["sd"])

    def test_wrong_links_duplicate_same_count_and_disallowed_modification(self):
        edits = [
            dict(links=[1]),
            dict(slot=1),
            dict(accepted=False),
            dict(detected=False),
            dict(scale=0),
            dict(output_error=1.0),
            dict(index=2),
        ]
        for change in edits:
            m = sample()
            m["endpoints"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                rec.endpoint_clip(m, "C7")
        m = sample()
        m["missing"][0]["offset_indices"] = [2, 0]
        with self.assertRaisesRegex(ValueError, "关联端点"):
            rec.endpoint_clip(m, "C7")

    def test_visible_cells_rechecked(self):
        members = [dict(rec.endpoint_clip(sample(), "C7"), draw=d) for d in (1, 2, 3)]
        rows = [dict(rec.endpoint_round([m]), draw=m["draw"]) for m in members]
        data = dict(
            query="offset-endpoints",
            order=["C7"],
            members=members,
            roster=[[1, 100]],
            rounds=rows,
            summary={"C7": rec.endpoint_summary("C7", rows)},
        )
        cells = table.cells(data)
        self.assertEqual(cells["C7"]["associated"]["total"], 3)
        self.assertEqual(cells["C7"]["output_nme"]["displayed"], "0.500 ± 0.000")
        titles = table.caption(data, cells)
        text = table.render(data, cells, titles)
        self.assertEqual(table.check_table(data, text, titles), cells)
        for bad in [
            text.replace("0.500", "1.000"),
            text.replace("PAD", "SOR"),
            text.replace("C7", "C5"),
        ]:
            with self.assertRaises(ValueError):
                table.check_table(data, bad, titles)
        data["summary"]["C7"]["input_nme"]["draws"] = [1, 3, 2]
        with self.assertRaisesRegex(ValueError, "有效轮"):
            table.cells(data)


@unittest.skipUnless(os.getenv("ATSR_P4_JOIN"), "需显式指定锁定的同批 P4 联合清单")
class Archive(unittest.TestCase):
    def setUp(self):
        self.join = Path(os.environ["ATSR_P4_JOIN"]).resolve()
        self.pin = os.environ["ATSR_P4_JOIN_SHA256"]
        self.manifest = rec.document(self.join, self.pin)
        self.docs, self.pins = rec._joint(self.join, self.manifest)

    def test_single_source_loss_and_recovery_without_upstream_calls(self):
        import torch
        import atsr

        def forbid(*args, **kwargs):
            raise AssertionError("禁止模型加载、推理、修复和联网")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(torch, "load", forbid),
            patch.object(torch.nn.Module, "__call__", forbid),
            patch.object(atsr.pipeline, "repair_window", forbid),
            patch.object(socket.socket, "connect", forbid),
            patch.dict(
                sys.modules,
                {
                    m: None
                    for m in (
                        "utils.experiment.predict",
                        "utils.experiment.scoring.ofmr_review",
                        "utils.experiment.scoring.ofmr_fill",
                        "utils.experiment.scoring.ofmr_endpoints",
                        "mpgcn",
                    )
                },
            ),
        ):
            root = Path(tmp).resolve()
            manifest = root / "join.json"
            save(manifest, self.manifest)
            pin = sha(manifest)
            paths = {}
            for k, ref in self.manifest["sources"].items():
                path = root / ref["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((self.join.parent / ref["path"]).read_bytes())
                paths[k] = path

            def generate(q, kind=None):
                dest = Path(tempfile.mkdtemp(dir=root))
                path, digest = (
                    (paths[kind], self.pins[kind]) if kind else (manifest, pin)
                )
                result = rec.export(dest, q, path, digest, None, None)
                return result["files"], read(dest / q / "detail.json")

            files, detail = generate("offset-endpoints")
            self.assertEqual(len(detail["linked_recovery"]), 9)
            self.assertTrue(
                all(r["not_recovered"] is not None for r in detail["linked_recovery"])
            )
            for missing in ("D11", "D12"):
                original = paths[missing].read_bytes()
                paths[missing].unlink()
                with self.assertRaises(FileNotFoundError):
                    generate("offset-endpoints")
                if missing == "D11":
                    independent, solo = generate("offset-endpoints", "D12")
                    self.assertEqual(
                        independent["offset-endpoints/table.tex"],
                        files["offset-endpoints/table.tex"],
                    )
                    self.assertTrue(
                        all(r["not_recovered"] is None for r in solo["linked_recovery"])
                    )
                else:
                    for query in ("fill-overall", "fill-modified"):
                        self.assertEqual(len(generate(query, "D11")[1]["rounds"]), 15)
                paths[missing].write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    generate("offset-endpoints")
                paths[missing].write_bytes(original)
                self.assertEqual(generate("offset-endpoints")[0], files)

    def test_semantic_mismatches_after_transport(self):
        # 先按独立摘要取得原件，再在内存中测试语义检查，绝不修改历史归档。
        for kind, doc in self.docs.items():
            for override in (
                dict(formal=True),
                dict(mode="Formal"),
                dict(ok=False),
                dict(verifier="0" * 64),
                dict(scope="real"),
                dict(members=doc["members"][:-1]),
            ):
                with self.assertRaises(ValueError):
                    rec._replay(doc | override, kind)
            swapped = doc["members"].copy()
            swapped[-2], swapped[-1] = swapped[-1], swapped[-2]
            with self.assertRaisesRegex(ValueError, "成员顺序"):
                rec._replay(doc | {"members": swapped}, kind)

        fill = rec._replay(self.docs["D11"], "D11")
        paired = {m["token"]: m for m in fill["members"]}
        m = next(m for m in self.docs["D12"]["members"] if m["endpoints"])
        paired[m["token"]]["truth_id"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "truth_id"):
            rec._replay(self.docs["D12"], "D12", paired)
        wrong = deepcopy(self.docs["D12"])
        next(m for m in wrong["members"] if m["endpoints"])["endpoints"][0]["links"] = [
            0,
            1,
        ]
        with self.assertRaisesRegex(ValueError, "关联"):
            rec._replay(wrong, "D12")
        for path in ("../verification.json", "/verification.json"):
            bad = deepcopy(self.manifest)
            bad["sources"]["D11"]["path"] = path
            with self.assertRaisesRegex(ValueError, "相对"):
                rec._joint(self.join, bad)
