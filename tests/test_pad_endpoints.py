"""V14–V16。以人工指定的缺口、分数和峰位独立核算。"""

from unittest import TestCase
import numpy as np

G = 1.330834063894972


def point(value, state):
    return dict(
        score=value,
        state=state,
        reasons=[2, 0 if value is not None else 2, 0] if state == 0 else [0, 0, 0],
    )


def seven():
    return [
        (point(x, i), point(y, j))
        for x, i, y, j in [
            (2.0, 3, None, 0),
            (2.0, 3, 1.5, 1),
            (2.0, 3, G, 2),
            (2.0, 3, 1.9, 3),
            (1.0, 2, 1.8, 3),
            (1.6, 1, 1.2, 1),
            (1.61, 1, 1.60, 1),
        ]
    ]


class Endpoints(TestCase):
    def test_v15(self):
        from utils.experiment.scoring.pad_endpoint_stats import summarize, transition

        rows = [transition(x, y, G) for x, y in seven()]
        result = summarize(rows)
        self.assertEqual(result["destinations"], [1, 1, 1, 1])
        self.assertEqual(result["loss"], [3, 4])
        self.assertEqual(result["decrease"], [5, 6])
        self.assertEqual(result["crossing"], [2, 5])
        self.assertEqual(result["lost_paired"], 2)
        self.assertEqual(result["intersection"], 2)
        self.assertEqual(result["lost_unpaired"], 1)
        self.assertEqual(result["delta_pp"], -200 / 7)
        self.assertEqual(
            result["median_score_delta"],
            np.median([b["score"] - a["score"] for a, b in seven()[1:]]),
        )
        no_peak = transition(point(1.5, 1), point(G, 2), G)
        self.assertTrue(no_peak["crossed"])
        self.assertFalse(no_peak["lost"])
        neighbor = transition(point(1.5, 3), point(G, 0), G)
        self.assertTrue(neighbor["crossed"] and neighbor["lost"])
        split = summarize(
            [
                transition(point(2.0, 3), point(1.8, 3), G),
                transition(point(1.5, 3), point(1.5, 1), G),
            ]
        )
        self.assertEqual(
            [split["decrease"][0], split["loss"][0], split["intersection"]], [1, 1, 0]
        )
        self.assertIsNone(summarize([])["delta_pp"])

    def test_v16(self):
        from utils.experiment.scoring.pad_endpoint_stats import ratio_series

        result = ratio_series([[1, 2], [1, 8], [0, 0]])
        self.assertEqual(result["check_sum"], [2, 10])
        self.assertEqual(result["valid"], 2)
        self.assertEqual(result["mean"], 31.25)
        self.assertEqual(round(result["sd"], 2), 26.52)
        self.assertEqual(ratio_series([[0, 2], [0, 0], [0, 0]])["state"], "single")
        self.assertEqual(ratio_series([[0, 0]] * 3)["reason"], "zero_denominator")

    def test_v14(self):
        from atsr.pad.gap_endpoint_indexer import _temporary
        from utils.experiment.scoring.pad_endpoints import trace

        holes = np.zeros((20, 1, 3), bool)
        holes[[0, 7, 8, 9, 10, 11], 0, 0] = True
        holes[[4, 6], 0, 1] = True
        holes[:, 0, 2] = True
        raw = np.arange(120, dtype=float).reshape(20, 1, 3, 2)
        z = dict(
            raw=raw,
            occupied=np.array([True]),
            observed=~holes,
            nonfinite=np.zeros_like(holes),
            explicit_missing=holes,
            **_temporary(raw, ~holes, holes),
        )
        artificial = np.zeros_like(holes)
        artificial[7:12, 0, 0] = True
        ordered = [[0, 0, 6], [0, 0, 12], [0, 1, 5], [0, 1, 10]]
        data = trace(z, artificial, ordered)
        self.assertEqual([t for m, j, t in data["used"] if j == 0], [1, 6, 12])
        self.assertEqual(data["endpoint"], [0, 1, 2])
        self.assertEqual(data["shared"], [0, 1])
        self.assertEqual(data["mcti_only"], [2])
        self.assertEqual(data["artificial_only"], [])
        self.assertEqual(len(data["references"][2]), 2)
        self.assertEqual(len(data["gaps"]), 28)
        self.assertTrue(all(r[6:8] == [-1, -1] for r in data["gaps"] if r[1] == 2))
        self.assertEqual(
            trace(z, np.zeros_like(holes), ordered)["mcti_only"], [0, 1, 2]
        )
        z["left_frame"][7, 0, 0] = 5
        with self.assertRaisesRegex(ValueError, "endpoint"):
            trace(z, artificial, ordered)

    def test_different_source_same_clip(self):
        from tests.test_pad_offsets import check_overlap

        check_overlap(self, ["C4", "C5", "C6"], "B")

    def test_independent_groups_and_optional_d1(self):
        from utils.experiment import pad_cli
        from utils.io import read
        from tests.test_pad_offsets import prepared
        from unittest.mock import patch
        from utils.experiment.scoring import pad_endpoints

        f, fit, runs = prepared(self, ["C4", "C5", "C6"])

        def score(*options, blocked=None, paths=runs):
            return read(
                f.cli(
                    pad_cli.score,
                    "--score-pad-offsets",
                    "B",
                    "--runs",
                    *paths,
                    "--calibration-run",
                    fit,
                    *options,
                    blocked=blocked,
                )
            )

        both = score()
        self.assertEqual(both["actual"], 18)
        self.assertEqual(set(both["result"]["comparisons"]), {"C5", "C6"})
        a = f.cli(
            pad_cli.predict,
            "--pad",
            f.prepare("C5", "C6"),
            "--pad-scheme",
            "A",
            "--run-name",
            "a",
        )
        checked = score("--without-mcti", a)
        self.assertEqual(checked["result"]["figure"], both["result"]["figure"])
        for c in ["C5", "C6"]:
            for i, r in enumerate(checked["result"]["comparisons"][c]["rounds"]):
                groups = r["groups"]
                self.assertEqual(sum(r["d1"]), groups["endpoint"]["base_rec"][1])
                for side, field in (("C4", "base_rec"), (c, "compound_rec")):
                    rate = checked["result"]["rounds"][side][i]["metrics"]["rec"]
                    self.assertEqual(
                        sum(g[field][0] for g in groups.values()), rate["numerator"]
                    )
                    self.assertEqual(
                        sum(g[field][1] for g in groups.values()), rate["denominator"]
                    )
        solo = score("--compound", "C5", paths=runs[:1])
        self.assertEqual(solo["actual"], 12)
        self.assertEqual(
            solo["result"]["comparisons"]["C5"], both["result"]["comparisons"]["C5"]
        )
        trace = pad_endpoints.trace

        def wrong_origin(*args):
            data = trace(*args)
            if data["gaps"]:
                data["gaps"][0][5] = not data["gaps"][0][5]
            return data

        with patch.object(pad_endpoints, "trace", side_effect=wrong_origin):
            self.assertFalse(score(blocked="gap provenance")["ok"])

        def wrong(*args):
            data = trace(*args)
            if data["endpoint"]:
                data["endpoint"][0] = -1
            return data

        with patch.object(pad_endpoints, "trace", side_effect=wrong):
            self.assertFalse(score(blocked="actual endpoint order")["ok"])
