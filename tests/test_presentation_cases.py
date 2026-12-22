"""图 20 的手算合成样例。无需模型、预测或历史归档。"""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from utils.io import read, save, sha
from utils.experiment.inputs.build import fingerprint
from utils.experiment.scoring import presentation_cases as cases
from utils.experiment.scoring import presentation_case_plot as plot
from utils.experiment.scoring.presentation_59a import member


def point(x, y, key=(0, 0, 0), state="accepted", scale=1.0):
    return dict(
        point=list(key),
        frame=100 + key[2],
        reference=[0, 0],
        xin=[x, 0],
        xrep=[y, 0],
        status=state,
        scale=scale,
    )


def trial(condition, draw, codes, *groups):
    templates = [dict(nme_off=cases.nme(g)) for g in groups]
    deltas = [t["nme_off"]["delta"] for t in templates]
    return dict(
        condition=condition,
        draw=draw,
        codes=codes,
        templates=templates,
        delta_nme_off=deltas,
        figure20=cases.population(codes, deltas),
    )


def choose(*rows, clips=((2, 100),)):
    return cases.select(
        rows, [["synthetic/test", *k] for k in clips], list(range(len(clips)))
    )


def example(group, *, local=True):
    y = 1
    states = []
    for i, m in enumerate((3, -2, 4 if group == "corrected" else 0)):
        scores = [0, m, -1, -3, -2, -4, -3, -6]
        states.append(dict(**member(str(i), scores, y), scores=scores, piece=str(i)))
    scene = None
    if local:
        poses = [[[xy, None, [6, 4]] + [None] * 14] for xy in ([0, 0], [2, 0], [0, 0])]
        scene = dict(frame=100, slot=0, joint=0, gain=2, skeletons=poses)
    return dict(
        selection=dict(
            group=group, condition="C5", draw=1, member=["synthetic/test", 2, 100]
        ),
        states=states,
        scene=scene,
        count=1,
        before=2,
        after=0,
    )


def demo(*examples):
    rules = cases.policy()
    groups = {e["selection"]["group"] for e in examples}
    return dict(
        schema=cases.SCHEMA,
        mode="synthetic-Verify",
        formal_eligible=False,
        rules=rules,
        rules_sha256=fingerprint(rules),
        examples=examples,
        selection={
            "omitted": {k: "no eligible clip" for k in cases.GROUPS if k not in groups}
        },
    )


class Selection(unittest.TestCase):
    def test_all_common_offsets_and_invalid_scale(self):
        stats = cases.nme(
            [
                point(4, 2),
                point(3, 3, state="missed"),
                point(2, 2, state="unavailable"),
                point(1, 1, state="rejected"),
                point(2, 3),
                point(4, 0, scale=None),
            ]
        )
        self.assertEqual(
            (stats["count"], stats["total"], stats["invalid_scale"]), (5, 6, 1)
        )
        self.assertEqual(
            (stats["before"], stats["after"], stats["delta"]), (12 / 5, 11 / 5, -1 / 5)
        )
        self.assertEqual(stats["local_indices"], [0])
        self.assertIsNone(cases.nme([])["delta"])
        self.assertIsNone(cases.nme([point(2, 0, scale=None)])["before"])
        for k in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                cases.nme([point(1, 0, scale=k)])

    def test_tiny_negative_and_no_eligible_local_point(self):
        # 大误差抵消了两个均值的差，但逐点差仍严格为负。
        points = [
            point(1e16, 1e16, state="missed"),
            point(1e-12, 0),
            point(1e-6, 0, scale=0.1),
            point(1, 0, scale=1e6),
        ]
        r = trial("C5", 1, ["001"], points)
        stats = r["templates"][0]["nme_off"]
        self.assertEqual(stats["before"], stats["after"])
        self.assertLess(stats["delta"], 0)
        self.assertFalse(stats["local_indices"])
        selected = choose(r)["chosen"][0]
        self.assertIsNone(selected["point_index"])
        self.assertTrue(selected["point_reason"])
        self.assertIsNone(cases._scene(selected, r, {}))
        pop = cases.population(
            ["101", "001", "100", "000", "111", "110"], [-1e-15, 0, None, 0.1, -1, -2]
        )
        self.assertEqual(pop["corrected"]["selected_indices"], [0])
        self.assertEqual(pop["still_wrong"]["evaluable_indices"], [3])
        self.assertEqual(pop["still_wrong"]["lower"], 0)

    def test_same_clip_first_draw_and_condition_priority(self):
        def one(c, d, code, gain=2):
            return trial(c, d, [code], [point(gain, 0)])

        c5 = [one("C5", 1, "111"), one("C5", 2, "101"), one("C5", 3, "100")]
        c6 = [one("C6", 1, "001"), one("C6", 2, "000"), one("C6", 3, "001", 10)]
        first = choose(*c5, *c6)
        self.assertEqual(first["shared_condition"], "C5")
        a, b = first["chosen"]
        self.assertEqual((a["draw"], b["draw"], a["member"]), (2, 3, b["member"]))
        second = choose(*c5[:2], *c6)
        self.assertEqual(second["shared_condition"], "C6")
        self.assertEqual([s["draw"] for s in second["chosen"]], [1, 2])
        split = choose(*c5[:2], c6[1])
        self.assertIsNone(split["shared_condition"])
        self.assertEqual([s["condition"] for s in split["chosen"]], ["C5", "C6"])
        single = choose(c6[1])
        self.assertEqual(list(single["omitted"]), ["corrected"])
        self.assertEqual(single["chosen"][0]["code"], "000")
        self.assertEqual(choose(c5[0])["chosen"], [])

    def test_signed_median_numeric_ties_and_local_order(self):
        # 成对浮点值的中点不一定可表示，同距按视频及片段数值排序。
        points = [[point(0.1, 0)], [point(0.2, 0)]]
        row = trial("C6", 1, ["001", "101"], *points)
        for keys in (((10, 2), (2, 10)), ((2, 10), (2, 2))):
            s = choose(row, clips=keys)["chosen"][0]
            self.assertEqual(s["index"], 1)
            self.assertAlmostEqual(s["clip_median"], -0.15)
        pts = [
            point(g, 0, k)
            for g, k in [
                (3, (1, 0, 0)),
                (3, (0, 1, 0)),
                (3, (0, 0, 9)),
                (3, (0, 0, 1)),
                (2, (0, 0, 0)),
                (5, (0, 0, 2)),
            ]
        ]
        row = trial("C5", 1, ["100"] * 3, [point(2, 0)], pts, [point(9, 0)])
        s = choose(row, clips=((2, 1), (2, 2), (2, 3)))["chosen"][0]
        self.assertEqual((s["index"], s["point_index"], s["gain_median"]), (1, 3, 3))


class Art(unittest.TestCase):
    def test_zero_margin_missing_coordinates_and_symmetric_scale(self):
        ex = example("still_wrong")
        last = ex["states"][-1]
        self.assertEqual(
            (last["margin"], last["prediction"], last["competitor"], last["correct"]),
            (0, 0, 0, False),
        )
        self.assertEqual(plot.margin_scale([ex]), 3)
        self.assertEqual(plot.margin_scale([{"states": [last]}]), 1)
        self.assertEqual(plot.signed(0), "0")
        self.assertTrue(plot.signed(-1e-10).startswith("−"))
        pose = [[0, 0], [2, 4], None]
        view = plot.transform([pose], (10, 16))
        self.assertEqual(plot.project(pose, view, 5, 8), [(1, 0), (9, 16), None])

    def test_empty_has_no_figure_or_reference_and_rejects_wrong_rules(self):
        data = demo()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(plot.publish(root, data)["examples"], 0)
            self.assertEqual([p.name for p in root.iterdir()], ["caption.json"])
            titles = read(root / "caption.json")
            self.assertIsNone(titles["reference"])
            self.assertEqual(set(titles["omitted"]), set(cases.GROUPS))
            for fields in (
                dict(formal=True),
                dict(formal_eligible=True),
                dict(mode="Formal"),
                dict(rules_sha256="0" * 64),
            ):
                with self.assertRaises(ValueError):
                    plot.publish(root, data | fields)

    def test_independently_pinned_detail_and_missing_font(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "detail.json"
            save(path, demo())
            digest = sha(path)
            save(path, demo(example("corrected")))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                plot.redraw(path.parent / "unused", path, digest)
            with patch.dict(os.environ, {"ATSR_FONT_DIR": str(path.parent)}):
                with self.assertRaisesRegex(FileNotFoundError, "ATSR_FONT_DIR"):
                    plot._fonts()

    @unittest.skipUnless(os.getenv("ATSR_FONT_DIR"), "需指定学校字体")
    def test_two_panels_one_panel_and_no_local_marker(self):
        for examples in (
            [example("corrected"), example("still_wrong")],
            [example("corrected", local=False)],
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                info = plot.publish(root, demo(*examples))
                self.assertEqual(info["examples"], len(examples))
                titles = read(root / "caption.json")
                audit = read(root / "visible.json")
                self.assertIn("fig:repair-predictions", titles["reference"])
                self.assertEqual(audit["limits"], [-4, 4])
                texts = list(audit["texts"].values())
                self.assertIn("+4.00", texts)
                self.assertIn("−2.00", texts)
                self.assertTrue((root / "figure.pdf").read_bytes().startswith(b"%PDF"))
                if len(examples) == 1:
                    self.assertFalse(audit["scenes"])
                    self.assertIn("无符合条件的局部关节", titles["note"])
                    self.assertIn("仍然判错组", titles["note"])
                    self.assertFalse(any("(a)" in s or "(b)" in s for s in texts))
                    continue
                self.assertEqual(len(audit["scenes"]), 2)
                marks = audit["scenes"][0]["marks"]
                self.assertEqual([m["xy_px"] for m in marks], [[0, 0], [2, 0], [0, 0]])
                marks[0]["xy_mm"][0] += 1
                with self.assertRaisesRegex(ValueError, "错位"):
                    plot.check_svg(root / "figure.svg", audit)
                audit["texts"]["read-0"] = "错误读数"
                with self.assertRaisesRegex(ValueError, "读数"):
                    plot.check_svg(root / "figure.svg", audit)


@unittest.skipUnless(os.getenv("ATSR_CASE_RECEIPT"), "需显式指定 P6 联合评分合成归档")
class Archive(unittest.TestCase):
    def test_relocate_damage_restore_and_redraw(self):
        import shutil
        import socket
        import sys

        import atsr
        import torch
        from utils.experiment.scoring import presentation_archive as archive

        receipt = Path(os.environ["ATSR_CASE_RECEIPT"]).resolve()
        pin = os.environ["ATSR_CASE_PIN"]

        def deny(*args, **kwargs):
            raise AssertionError("只读复算期间禁止加载模型、推理、修复和联网")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(torch, "load", deny),
            patch.object(torch.nn.Module, "__call__", deny),
            patch.object(atsr.pipeline, "repair_window", deny),
            patch.object(socket.socket, "connect", deny),
            patch.dict(
                sys.modules,
                {
                    "utils.experiment.predict": None,
                    "utils.experiment.scoring.recognition_matrix": None,
                    "utils.experiment.scoring.recognition_association": None,
                    "utils.experiment.scoring.recognition_comparison": None,
                    "mpgcn": None,
                },
            ),
        ):
            root = Path(tmp).resolve()
            command = archive.document(receipt, pin)["command"]
            seal = archive.sibling(
                receipt, archive.option(command, archive.MATRIX), "seal.json"
            )
            binding = archive.sibling(
                receipt, archive.option(command, "--binding"), "binding.json"
            )
            original = cases.export(root, cases.QUERY, receipt, pin, None, None)
            files = original["files"]
            detail = root / cases.QUERY / "detail.json"
            data = read(detail)
            self.assertEqual((original["pieces"], len(data["rounds"])), (13, 6))
            copy = root / "sealed"
            copy.mkdir()
            for file in [
                seal,
                binding,
                *(seal.with_name(k + ".npz") for k in data["cases"]),
            ]:
                shutil.copyfile(file, copy / file.name)
            args = cases.QUERY, receipt, pin, copy / seal.name, copy / binding.name
            fault = next(copy.glob("*.npz"))
            snapshot = fault.read_bytes()
            fault.write_bytes(snapshot[:-1] + bytes([snapshot[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, fault.stem):
                cases.export(root / "damaged", *args)
            self.assertFalse((root / "damaged" / cases.QUERY).exists())
            fault.write_bytes(snapshot)
            out = root / "restored"
            out.mkdir()
            self.assertEqual(files, cases.export(out, *args)["files"])
            redraw = root / "redraw"
            plot.redraw(redraw, detail, files[cases.QUERY + "/detail.json"])
            for name, digest in files.items():
                self.assertEqual(sha(root / name), digest)
                if Path(name).name != "detail.json":
                    self.assertEqual(sha(redraw / Path(name).name), digest)
