"""F13 只用合成身份及假时钟。按固定脚本独立手算窗口和三个有效轮。"""

from copy import deepcopy
import json
import sys
from unittest import TestCase
from unittest.mock import patch

from utils.experiment import preflight_recognition as rec
from utils.experiment import preflight_timing as clock
from utils.experiment.preflight import digest
from utils.experiment.scoring import timing_events


class Timing(TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(sys.modules, {"torch": None, "mpgcn": None}):
            cls.source, cls.key = rec.synthetic_recognition()
        names = [f"AT-SR:C5:{draw}" for draw in (1, 2, 3)]
        # 只提供所需的三份数组。其余封存索引不变，不能依赖任何评分入口。
        cls.source = cls.source | dict(
            pieces={k: cls.source["pieces"][k] for k in names}
        )
        with patch.object(rec.RecognitionStub, "receive", side_effect=AssertionError):
            cls.report, cls.pin = clock.simulate_timing(cls.source, cls.key)

    def test_windows_and_denominators(self):
        r = self.report
        self.assertFalse(r["measured"])
        self.assertFalse(r["formal_eligible"])
        self.assertTrue(all(v is None for v in r["measurements"].values()))
        self.assertEqual(r["recognition_pin"], self.key)
        self.assertEqual(r["identity_pin"], self.source["identity_pin"])
        sim = r["simulation"]
        self.assertEqual(sim["policy"]["backend"], "synthetic-clock")
        self.assertEqual(sim["policy"]["excluded"], ["file_io", "scoring", "plotting"])
        batches = r["events"]["batches"]
        self.assertEqual(len(batches), 3 * 84)
        # 固定脚本一次结束同步消耗 500 个虚拟刻度。开始同步在窗口之外。
        methods = {
            "repair_ms": 1,
            "feature_and_mask_ms": 2,
            "inference_ms": 3,
            "end_to_end_ms": 6,
        }
        for i, row in enumerate(sim["rounds"]):
            draw = i + 1
            part = batches[84 * i : 84 * (i + 1)]
            self.assertEqual((row["draw"], row["n"], row["batches"]), (draw, 1337, 84))
            self.assertEqual(row["last_batch"], dict(real=9, padding=7))
            self.assertEqual([v["batch"]["padding"] for v in part], [0] * 83 + [7])
            actual = [x for b in part for x in b["batch"]["members"]]
            self.assertEqual(actual, self.source["members"])
            for name, weight in methods.items():
                ns = 84 * (16 * 10_000 * draw * weight + 500)
                self.assertEqual(row["total_ns"][name], ns)
                self.assertEqual(row["per_clip_ms"][name], ns / 1_337_000_000)
            totals = row["total_ns"]
            split = sum(totals[k] for k in methods if k != "end_to_end_ms")
            self.assertEqual(split - totals["end_to_end_ms"], 84 * 1000)
        for name, weight in methods.items():
            # 三轮脚本成等差数列。均值为第二轮，样本标准差为公差。
            summary = sim["per_clip_ms"][name]
            self.assertEqual(summary["n"], 3)
            self.assertAlmostEqual(
                summary["mean"], 84 * (16 * 10_000 * 2 * weight + 500) / 1_337_000_000
            )
            self.assertAlmostEqual(
                summary["sd"], 84 * 16 * 10_000 * weight / 1_337_000_000
            )

    def test_replay_without_clock_or_recognition(self):
        with (
            patch.object(rec.RecognitionStub, "receive", side_effect=AssertionError),
            patch.object(timing_events, "simulate", side_effect=AssertionError),
            patch.object(timing_events, "capture", side_effect=AssertionError),
            patch.object(timing_events, "SyntheticClock", side_effect=AssertionError),
        ):
            restored = json.loads(json.dumps(self.report, allow_nan=False))
            result = clock.verify_timing(restored, self.pin, self.source, self.key)
            self.assertEqual(result, self.report)
            result["events"]["batches"][0]["timers"].clear()
            self.assertEqual(digest(restored), self.pin)
            with self.assertRaises(ValueError):
                clock.verify_timing(restored, None, self.source, self.key)

    def test_refuse_before_clock(self):
        pieces = self.source["pieces"].copy()
        k = "AT-SR:C5:2"
        broken = deepcopy(pieces[k])
        broken["inputs"][:2] = reversed(broken["inputs"][:2])
        with patch.object(timing_events, "simulate", side_effect=AssertionError):
            for seal, pin in (
                (self.source, None),
                (self.source | dict(pieces=pieces | {k: broken}), self.key),
                (self.source | dict(pieces={k: pieces[k]}), self.key),
            ):
                with self.assertRaises(ValueError):
                    clock.simulate_timing(seal, pin)
            plan = rec.timing_plan(self.source, self.key)
            plan["rounds"][0]["members"][:2] = reversed(
                plan["rounds"][0]["members"][:2]
            )
            with patch.object(rec, "timing_plan", return_value=plan):
                with self.assertRaisesRegex(ValueError, "handoff"):
                    clock.simulate_timing(self.source, self.key)

    def test_reject_events_even_with_new_receipt(self):
        for fault in (
            "sync_before",
            "sync_after",
            "read",
            "owner",
            "padding",
            "sum",
            "missing",
            "policy",
            "measured",
        ):
            with self.subTest(fault=fault):
                bad = deepcopy(self.report)
                events = bad["events"]
                tail = events["batches"][-1]
                timers = tail["timers"]
                if fault.startswith("sync_"):
                    timers[0][fault] = False
                elif fault == "read":
                    timers[1]["operations"][0]["step"] = "file_io"
                elif fault == "owner":
                    timers[3]["operations"][0]["owners"] = timers[0]["operations"][0][
                        "owners"
                    ]
                elif fault == "padding":
                    tail["batch"]["padding"] = 0
                elif fault == "sum":
                    timers[3]["end_ns"] = timers[3]["start_ns"] + sum(
                        t["end_ns"] - t["start_ns"] for t in timers[:3]
                    )
                elif fault == "missing":
                    events["batches"].pop()
                elif fault == "policy":
                    events["policy"]["warmup"] = 1
                else:
                    events["measured"] = True
                with self.assertRaises(ValueError):
                    clock.verify_timing(bad, digest(bad), self.source, self.key)

    def test_reject_summary_or_source_and_restore(self):
        for fault in (
            "wrong_draw",
            "roster",
            "source",
            "measured",
            "duration",
            "padding",
            "population_sd",
            "relative",
        ):
            with self.subTest(fault=fault):
                bad = deepcopy(self.report)
                if fault == "wrong_draw":
                    bad["plan"]["rounds"][0]["draw"] = 2
                elif fault == "roster":
                    bad["plan"]["rounds"][2]["members"].reverse()
                elif fault == "source":
                    bad["recognition_pin"] = "other"
                elif fault == "measured":
                    bad["measured"] = True
                elif fault == "duration":
                    bad["measurements"]["repair_ms"] = 0.0
                elif fault == "padding":
                    r = bad["simulation"]["rounds"][1]
                    r["per_clip_ms"]["repair_ms"] = r["total_ns"]["repair_ms"] / (
                        84 * 16 * 1_000_000
                    )
                elif fault == "population_sd":
                    bad["simulation"]["per_clip_ms"]["inference_ms"]["sd"] *= (
                        2 / 3
                    ) ** 0.5
                else:
                    bad["relative_overhead"] = 1.0
                with self.assertRaises(ValueError):
                    clock.verify_timing(bad, digest(bad), self.source, self.key)
        self.assertEqual(
            clock.verify_timing(self.report, self.pin, self.source, self.key),
            self.report,
        )
