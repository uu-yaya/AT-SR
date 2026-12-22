"""合成小例独立核算。正负区间、同数错件和舍入不能靠全零历史样例检出。"""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from utils.io import bits, read, save, sha
from utils.experiment import recognition_contract as rc
from utils.experiment.inputs.manifests import content
from utils.experiment.scoring import (
    presentation_control_values as values,
    presentation_controls as tables,
    presentation_intervals as ci,
)


def example():
    return dict(
        labels=[0, 0, 0, 0, 0],
        roster=[("test", v, i) for i, v in enumerate([2, 3, 3, 3, 3])],
        members=list("ABCDE"),
        assignment=list(range(5)),
        predictions={"a": [1, 1, 0, 1, 0], "b": [0, 0, 1, 2, 0]},
        metrics={"a": dict(mca=0.4, mpca=None), "b": dict(mca=0.6, mpca=None)},
    )


class Pairs(unittest.TestCase):
    def test_signed_flip_and_distinct_wrong_to_wrong(self):
        data = example()
        pair, idx = values.pair(data, "a", "b", 1)
        self.assertEqual(
            pair["videos"],
            [
                dict(video=2, n=1, left=0, right=1, net=1),
                dict(video=3, n=4, left=2, right=2, net=0),
            ],
        )
        self.assertEqual(pair["pp"], 20)
        self.assertEqual(values.pair(data, "b", "a", 1)[0]["pp"], -20)
        self.assertEqual(idx, dict(pf=[0, 1], nf=[2], wrong_to_wrong=[3]))
        rows = [dict(local=i < 2, input=i < 4) for i in range(5)]
        ids = values.locations(
            data["assignment"], rows, *data["predictions"].values(), data["labels"]
        )
        self.assertEqual(
            ids, dict(local=[0, 1], input=[0, 1, 2, 3], prediction=[0, 1, 2, 3], pf=[0, 1], nf=[2])
        )
        with self.assertRaisesRegex(ValueError, "indices"):
            values.match(dict(indices=ids), dict(indices=dict(ids, local=[0, 2])), "62/C5/ITRC")

    def test_misplaced_same_count_video_and_missing_round(self):
        data = example()
        pair, _ = values.pair(data, "a", "b", 1)
        with self.assertRaisesRegex(ValueError, "videos"):
            values.match(dict(pair, videos=pair["videos"][::-1]), pair, "62/C5/SCG/1")
        with self.assertRaisesRegex(ValueError, "轮次"):
            values.compare(
                dict(draws=[1, 2, 3]), "59b/C5/Miss-Only", dict(rounds=[]), "C5", "Miss-Only"
            )

    def test_eight_plus_eight_joint_subset(self):
        controls, ablation, joint = values.catalog(rc.config())
        self.assertEqual([k for k in controls if k.startswith("59b/C7")], ["59b/C7/Miss-Only"])
        self.assertEqual(len(controls), 8)
        self.assertEqual(len(ablation), 8)
        self.assertEqual(len(joint), 12)
        self.assertEqual(list(joint)[4:], list(ablation))
        self.assertEqual(rc.expand(list(joint)), rc.expand(["intervals"]))
        self.assertEqual(len(rc.expand(list(joint))), 48)
        records = [dict(condition=c, method=m, pp=0) for c, m in controls.values()]
        records[3], records[4] = records[4], records[3]
        with self.assertRaisesRegex(ValueError, "59b/C5/Miss-Only/method"):
            values.row_map(dict(table59b=records), True)

    def test_local_members_from_sealed_values(self):
        x = np.array([[0.0, 0.0], [2.0, 2.0], [0.1, 0.1]])
        y = x + np.array([[1e-6, 0.0], [0.0, 2e-6], [0.0, 0.0]])
        idx = np.array([[0, 0, 0, i] for i in range(3)])
        on = np.array([True] * 3)
        self.assertEqual(
            values.local(
                "ITRC",
                dict(sor_idx=idx, sor_available=on, sor_candidate_xy=x),
                dict(
                    trace_sor_idx=idx,
                    trace_sor_available=np.array([True, True, False]),
                    trace_sor_candidate_xy=y,
                ),
                "case",
            ),
            [[0, 0, 1], [0, 0, 2]],
        )
        self.assertEqual(values.local("SCG", dict(xoff=x), dict(trace_xoff=y), "case"), [[1]])
        self.assertEqual(
            values.local(
                "OFMR",
                dict(fill_coordinates=x, fill_write=on),
                dict(fill_coordinates=y, fill_write=np.array([False, True, True])),
                "case",
            ),
            [[0], [1]],
        )

    def test_c14_float32_and_crossing(self):
        # 64 附近的 float32 间隔大于 1e-6。第一项合并，第二项跨过舍入分界。
        pre = np.array([[64.0], [64.0000037]])
        post = np.array([[64.000002], [64.0000039]])
        a, b = pre.astype(np.float32), post.astype(np.float32)
        self.assertEqual(np.flatnonzero(abs(pre - post) > 1e-6).tolist(), [0])
        self.assertEqual(np.flatnonzero(abs(a - b) > 1e-6).tolist(), [1])
        saved = dict(
            local=True,
            positions=[[1]],
            input=True,
            components=1,
            precision=dict(float32=dict(pre=content(a), post=content(b), changed=[[1]])),
        )
        x, y = dict(pre=pre, features=a), dict(post=post, features=b)
        row = values.template("RMFM", x, y, saved, "C14")
        self.assertEqual(row["positions"], row["input_positions"])
        with self.assertRaisesRegex(ValueError, "positions"):
            values.template("RMFM", x, y, dict(saved, positions=[[0]]), "C14")
        with self.assertRaisesRegex(ValueError, "精度"):
            values.template("RMFM", dict(x, features=pre), y, saved, "C14")


class JointSample(unittest.TestCase):
    def test_clip_denominator_across_three_draws(self):
        # 两个视频各 1、4 个片段。第一组取同一视频两次，第二组各一次。
        left = np.array([[[0, 0, 0]], [[1, 1, 1]]])
        right = np.array([[[1, 0, 0]], [[1, 1, 1]]])
        sample = ci.replicate(left, right, np.array([1, 4]), np.array([[0, 0], [1, 0], [1, 1]]))
        self.assertEqual(sample["sample_size"].tolist(), [2, 5, 8])
        self.assertEqual(sample["round_net"].tolist(), [[[2, 0, 0]], [[1, 0, 0]], [[0, 0, 0]]])
        np.testing.assert_allclose(sample["difference_pp"][:, 0], [100 / 3, 100 / 15, 0])

    def test_wrong_indices_even_with_identical_multiplicities(self):
        a = np.array([[0, 1], [1, 0]])
        swapped = a[:, ::-1]
        stream = BytesIO()
        np.savez(stream, indices=swapped, counts=np.ones((2, 2), dtype=int))
        with self.assertRaisesRegex(ValueError, "indices"):
            ci.verify_arrays(
                stream.getvalue(),
                dict(indices=a, counts=np.ones((2, 2), dtype=int)),
                dict(indices=bits(swapped), counts=bits(np.ones((2, 2), dtype=int))),
            )

    def test_nonzero_sign_zero_boundary_and_exact_interpolation(self):
        den = np.full(10000, 3)
        for num, direction, exact in [
            (1, "increase", "100/3"),
            (-1, "decrease", "-100/3"),
            (0, "includes_zero", "0"),
        ]:
            row = ci.bounds(np.full(10000, num), den)
            self.assertEqual(row["direction"], direction)
            self.assertEqual(row["bounds_exact_pp"], [exact, exact])
        # 排序后第 249 项为 -39，第 250 项为 +1，线性插值下端恰为零。
        net = np.ones(10000, dtype=int)
        net[:250] = -39
        for sign in (1, -1):
            row = ci.bounds(sign * net, np.full(10000, 100))
            self.assertEqual(row["direction"], "includes_zero")
            self.assertIn("0", row["bounds_exact_pp"])
        with self.assertRaisesRegex(ValueError, "分母"):
            ci.bounds(net[:9999], den[:9999])


def demo():
    data = example()
    data["query"] = values.ABLATION
    rows = {}
    for key, (c, m) in values.catalog(rc.config())[1].items():
        rounds = [
            values.pair(data, *order, i)[0]
            for i, order in enumerate([("a", "b"), ("b", "a"), ("a", "b")], 1)
        ]
        rows[key] = dict(condition=c, method=m, rounds=rounds, **values.summary(rounds))
    return dict(**data, order=list(rows), rows=rows)


class NativeTables(unittest.TestCase):
    def test_signed_rounding_and_same_value_different_key(self):
        data = demo()
        limits = {k: dict(key=k, bounds_pp=[-0.25, 0.5]) for k in data["order"]}
        title = tables.caption(data, True)
        tex = tables.render(data, title, limits)
        cells = tables.check(data, title, tex, limits)
        self.assertEqual(cells["62/C5/ITRC"]["pp"]["displayed"], "+6.667 ± 23.094")
        self.assertEqual(cells["62/C6/ITRC"]["ci"]["displayed"], "[−0.250, +0.500]")
        limits["62/C5/ITRC"] = limits["62/C6/ITRC"]
        with self.assertRaisesRegex(ValueError, "区间错行"):
            tables.check(data, title, tex, limits)
        with self.assertRaisesRegex(ValueError, "表源"):
            tables.check(data, title, tex.replace("6.667", "6.666"), limits)

    def test_missing_interval_retains_estimates_and_previous_run(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            data = demo()
            with (
                patch.object(
                    tables.archive, "open_archive", return_value=({"seal_sha256": "a"}, {})
                ),
                patch.object(tables.archive, "document", return_value={}),
                patch.object(tables, "rebuild", return_value=data),
                patch.object(
                    tables, "publish_intervals", side_effect=FileNotFoundError("replicates.npz")
                ),
            ):
                args = (out, values.ABLATION, out / "v", "x", out / "seal", None)
                with self.assertRaises(FileNotFoundError):
                    tables.export(*args)
                target = out / values.ABLATION
                saved = read(target / "interval-failure.json")
                self.assertEqual(len(saved["affected"]), 12)
                self.assertIn("estimates-table.tex", saved["retained"])
                self.assertFalse((target / "table.tex").exists())
                with self.assertRaises(FileExistsError):
                    tables.export(*args)
                for k, v in saved["retained"].items():
                    self.assertEqual(sha(target / k), v)

    def test_standalone_rebuild_has_no_other_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            query = values.ABLATION
            data = dict(
                demo(), mode="synthetic-Verify", formal_eligible=False, source={"stamp": "test"}
            )
            target = root / query
            target.mkdir()
            save(target / "detail.json", data)
            tables.write_table(target, data)
            name = "estimates-table.tex"
            expected = (target / name).read_text()
            files = {query + "/" + p.name: sha(p) for p in target.iterdir()}
            result = dict(source=data["source"], files=files)
            item = dict(id=query, status="checked", result=result)
            save(
                root / "index.json",
                dict(mode="synthetic-Verify", formal_eligible=False, items=[item]),
            )
            receipt = root / "verification.json"
            save(
                receipt,
                dict(
                    schema="atsr.presentation.verify.v1",
                    entry="--verify-presentation",
                    scope="synthetic",
                    mode="Verify",
                    ok=True,
                    formal=False,
                    formal_eligible=False,
                    index_sha256=sha(root / "index.json"),
                    exported=[query],
                ),
            )
            pin = sha(receipt)
            (target / name).unlink()
            with patch.object(tables.archive, "open_archive", side_effect=AssertionError):
                self.assertEqual(tables.redraw(receipt, pin, query, name), expected)
                with self.assertRaises(KeyError):
                    tables.redraw(receipt, pin, query, "intervals.tex")
                save(target / "detail.json", dict(data, formal_eligible=True))
                with self.assertRaisesRegex(ValueError, "digest"):
                    tables.redraw(receipt, pin, query, name)
