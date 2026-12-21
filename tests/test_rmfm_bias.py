"""D14 手算、有效轮、案例顺序与只读复评分。"""

from unittest.mock import patch
import unittest

import numpy as np
from tests.test_ofmr_fill import recovery
from utils.experiment import ofmr_cli
from utils.experiment.predict import rmfm as predict, ofmr
from utils.experiment.scoring import rmfm_bias as bias, rmfm_stage
from utils.io import read


def wrist():
    slots = np.arange(12) == 0
    miss = np.zeros((20, 12, 17), bool)
    miss[:, 0, 10] = True
    obs = np.broadcast_to(slots[None, :, None], miss.shape)
    ref = np.full((*miss.shape, 2), 90.0)
    ref[:, 0, 10, 0] = 100 + np.arange(20) * 5
    ball = np.full((20, 2), 120.0)
    ball[:, 0] += 15 * np.arange(20)
    data = predict.features(ref, obs & ~miss, miss, slots, ball)
    truth = dict(reference=ref, reference_observed=obs, missing=miss)
    z = dict(persons=np.arange(12), source_frames=np.arange(880, 900))
    return data, truth, z


class Bias(unittest.TestCase):
    def test_wrist_and_ball(self):
        d, t, z = wrist()
        rel = (0, 2, 0, 10)
        v = (1, 0, 0, 10)
        self.assertEqual([d["pre"][(*i, 0)] for i in (rel, v)], [-90.0, 0.0])
        clean = bias.reference(t, d["ball"])
        self.assertEqual([clean[(*i, 0)] for i in (rel, v)], [10.0, 5.0])
        for i, row in [((2, 0, 0, 17), [20, 120, 0]), ((3, 0, 0, 17), [10, 15, 0])]:
            self.assertEqual([x[(*i, 0)] for x in (clean, d["pre"], d["post"])], row)
        for artificial, n in [(True, 2), (False, 0)]:
            truth = dict(t, missing=t["missing"] & artificial)
            eligible = bias.eligible(d, truth, clean)
            self.assertEqual(sum(bool(eligible[i]) for i in (rel, v)), n)
        two = (3, 2, 0, 17)
        d["ball"][1] = 0
        eligible = bias.eligible(d, t, clean)
        self.assertTrue(eligible[two])
        self.assertFalse(eligible[3, 0, 0, 17])
        self.assertFalse(eligible[1, :, :, 17].any())
        for f in (0, 2):
            ball = d["ball"].copy()
            ball[f] = 0
            self.assertFalse(bias.eligible(dict(d, ball=ball), t, clean)[two])
        for x in (d["pre"], d["post"], clean):
            old = x[(*two, 0)]
            x[(*two, 0)] = np.nan
            self.assertFalse(bias.eligible(d, t, clean)[two])
            x[(*two, 0)] = old
        obs = t["reference_observed"].copy()
        obs[2, 0, 10] = False
        self.assertFalse(bias.eligible(d, dict(t, reference_observed=obs), clean)[two])

    def test_case(self):
        d, t, z = wrist()
        item = bias.clip(dict(condition="C14"), z, t, d)["bias"]
        point = item["candidate"]
        self.assertEqual(point["point"], [0, 10, 0])
        self.assertEqual(
            [c["label"] for c in point["components"]], ["J_relative", "V_1", "M_1"]
        )
        v = point["components"][1]
        self.assertEqual(v["window_frames"], [0, 1])
        self.assertEqual(v["source_frames"], [880, 881])
        self.assertEqual(
            [v[k] for k in ("clean", "pre", "post", "ae_pre", "ae_post")],
            [5, 0, 0, 5, 5],
        )
        self.assertEqual(item["groups"]["J_absolute"]["delta"], 0)
        self.assertGreater(item["groups"]["J_absolute"]["mae_pre"], 0)
        self.assertEqual(item["groups"]["V_2"]["delta"], 0)
        m = dict(bias=item, condition="C14", token="a", draw=2, video=1, anchor=5)
        candidates = [
            dict(m, draw=1, video=4, token="b"),
            dict(m, draw=1, video=4, anchor=3, token="c"),
            m,
        ]
        self.assertEqual(bias.figure(candidates)["selected"]["token"], "c")
        self.assertEqual(bias.figure(candidates[::-1]), bias.figure(candidates))
        self.assertIsNone(bias.figure([dict(m, bias=dict(candidate=None))])["selected"])

    def test_fallback_and_terminal_frame(self):
        d, t, z = wrist()
        clean = bias.reference(t, d["ball"])
        ok = bias.eligible(d, t, clean)
        # 只留绝对位置、骨向量、隔帧球节点 M。第二帧是隔帧运动的终点。
        chosen = np.zeros_like(ok)
        indices = [(0, 1, 2, 10), (2, 1, 2, 17), (2, 0, 2, 10), (3, 2, 0, 17)]
        for i in indices:
            self.assertTrue(ok[i])
            chosen[i] = True
        # 球节点 M 还读第 0 帧，令这一帧不参与人工缺失点排序。
        t["missing"][0, 0, 10] = False
        pick = bias.rmfm_case.candidate(z, t, d, clean, chosen)
        self.assertEqual(pick["point"], [0, 10, 2])
        self.assertEqual(
            [c["index"] for c in pick["components"]],
            [list(indices[i]) for i in (0, 2, 3)],
        )
        self.assertEqual(pick["components"][2]["source_frames"], [880, 882])

    def test_pool_and_draws(self):
        def group(n=0, a=0, b=0):
            return bias.measures(n, a, b)

        one = bias.combine([group(1, 10), group(9)])
        self.assertEqual(one["delta"], -1)

        def row(draw, x, y):
            items = {name: group() for name in bias.LABELS}
            items.update(J_relative=x, B_vector=y)
            return dict(draw=draw, groups=items, ok=True)

        rows = [
            row(1, one, group()),
            row(2, group(1, 0, 3), group()),
            row(3, group(), group(2, 2)),
        ]
        data = bias.summary(rows)
        x = data["groups"]["J_relative"]
        self.assertEqual(x["count"], 11)
        self.assertEqual(x["delta"]["mean"], 1)
        self.assertAlmostEqual(x["delta"]["sd"], 8**0.5)
        self.assertEqual(x["delta"]["draws"], [1, 2])
        self.assertEqual(data["H9"]["common_draws"], [])
        self.assertEqual(data["groups"]["B_vector"]["delta"]["status"], "single")
        self.assertIsNone(data["groups"]["B_vector"]["delta"]["sd"])
        self.assertIsNone(data["groups"]["V_1"]["delta"]["mean"])
        self.assertEqual(bias.summary([dict(rows[0], ok=False)])["blocked"], True)
        for added in ("C2", "C6"):
            rec: dict = dict(members=[], rounds=[])
            for c in ("C14", "C2", "C6"):
                for series in rows if c == added else [row(1, group(), group())]:
                    gid = (c, series["draw"])
                    rec["members"].append(
                        dict(
                            group=gid,
                            condition=c,
                            draw=series["draw"],
                            video=1,
                            anchor=1,
                            bias=dict(groups=series["groups"], candidate=None),
                        )
                    )
                    rec["rounds"].append(
                        dict(
                            condition=c,
                            draw=series["draw"],
                            group=gid,
                            ok=True,
                            clips=1,
                            groups={k: dict(dependent=100) for k in bias.LABELS},
                        )
                    )
            bias.summarize(rec)
            self.assertEqual(set(rec["D14"]), {"C14", added})
            self.assertTrue(all(len(g) == 8 for g in rec["D14"].values()))

    def test_post_seal_only(self):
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
        run = cli(ofmr_cli.predict, "--rmfm", ticket, "--run-name", "f")

        def score(blocked=None):
            return read(
                cli(
                    ofmr_cli.score,
                    "--score-rmfm",
                    run,
                    "--d14",
                    "--binding",
                    run.parents[1] / "private.json",
                    "--output-root",
                    out,
                    blocked=blocked,
                )
            )

        with (
            patch.object(predict, "features", side_effect=AssertionError),
            patch.object(ofmr, "recover", side_effect=AssertionError),
        ):
            first = score()
            self.assertNotIn("C0", first["D14"])
            file = run / (read(run / "predictions.json")[-1]["token"] + ".npz")
            raw = file.read_bytes()
            file.write_bytes(b"wrong")
            with (
                patch.object(rmfm_stage, "rebind", side_effect=AssertionError),
                patch.object(bias, "reference", side_effect=AssertionError),
            ):
                score("digest")
            file.write_bytes(raw)
            self.assertEqual(first["D14"], score()["D14"])
