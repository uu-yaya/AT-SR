"""V08。独立指定 20 个未扰动点、结构零和全窗缺失来源。"""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from tests import test_pad_metrics as helpers
from utils.experiment.scoring import pad_alarms as bg
from utils.io import read


def fixture():
    reference = np.zeros((20, 2, 17), bool)
    reference[6, 0] = True
    reference[6, 1, :3] = True
    truth = dict(
        reference_observed=reference,
        offset=np.zeros_like(reference),
        missing=np.zeros_like(reference),
    )
    # 让测试轨迹只有目标中心与指定的缺口参与检查。
    reference[:2] = True
    reference[18:] = True

    def side(changed):
        alarm = np.zeros((16, 2, 17), bool)
        alarm[4, 0, :2] = True
        alarm[4, 0, changed] = True
        return dict(
            can=alarm.copy(),
            alarm=alarm,
            explicit_missing=np.zeros_like(reference),
            persons=np.array([7, 9]),
            source_frames=np.arange(90, 110),
        )

    return side([5, 6, 7]), side([2, 3, 4]), truth


def rates(n=20, h=5):
    return {
        s: dict(
            uar=dict(numerator=h, denominator=n),
            prec=dict(denominator=h),
            rec=dict(numerator=0),
        )
        for s in "AB"
    }


def batch(clip):
    return [dict(analysis=dict(alarms=clip))]


class Alarms(TestCase):
    def test_v08_counts_and_conflicts(self):
        a, b, truth = fixture()
        rec = bg.clip({}, a, b, truth)
        r = bg.round_data("C2", batch(rec), rates())
        self.assertEqual(
            r["total"], dict(points=20, both=2, added=3, removed=3, neither=12, net=0)
        )
        self.assertEqual(r["uar_delta_pp"], 0)
        self.assertEqual(len(rec["changes"]), 6)
        self.assertEqual(r["strata"]["neither"]["neither"], 12)
        self.assertEqual(r["strata"]["B_only"]["removed"], 0)
        self.assertEqual(r["strata"]["A_only"]["added"], 0)
        for bad in (rec["changes"][1:], rec["changes"][1:] + rec["changes"][-1:]):
            with self.assertRaises(ValueError):
                bg.round_data("C2", batch(dict(rec, changes=bad)), rates())
        with self.assertRaises(ValueError):
            bg.round_data("C2", batch(rec), rates(19))
        a["can"][:] = False
        with self.assertRaises(ValueError):
            bg.clip({}, a, b, truth)

    def test_nearest_boundary_tie_and_track(self):
        native = np.zeros(20, bool)
        injected = native.copy()
        native[4] = True
        injected[8] = True
        self.assertEqual(
            bg.nearest(6, native | injected, injected),
            (2, [[4, "native"], [8, "injected"]]),
        )
        for missing, queries in [
            ([0, 19], {2: 2, 17: 2}),
            (range(7, 12), {4: 3, 5: 2, 6: 1, 12: 1, 13: 2, 14: 3}),
        ]:
            mask = np.zeros(20, bool)
            mask[missing] = True
            for t, d in queries.items():
                self.assertEqual(bg.nearest(t, mask, mask)[0], d)
        a, b, truth = fixture()
        for z in (a, b):
            z["explicit_missing"][[4, 8], 0, 2] = True
            z["explicit_missing"][5, 1, 3] = True
        truth["missing"][8, 0, 2] = True
        truth["reference_observed"][8, 0, 2] = True
        changes = bg.clip({}, a, b, truth)["changes"]
        self.assertEqual(changes[0]["nearest"], [[4, "native"], [8, "injected"]])
        self.assertEqual(changes[0]["person"], 7)
        self.assertEqual(changes[1]["gap"], "no_gap")
        self.assertEqual(changes[1]["nearest"], [])
        self.assertEqual(changes[3]["part"], "left_arm")
        for z in (a, b):
            z["explicit_missing"][5, 0, 5] = True
        with self.assertRaisesRegex(ValueError, "five"):
            bg.clip({}, a, b, truth)

    def test_zero_denominator(self):
        a, b, truth = fixture()
        truth["reference_observed"][:] = False
        for z in (a, b):
            z["can"][:] = False
            z["alarm"][:] = False
        r = bg.round_data("C0", batch(bg.clip({}, a, b, truth)), rates(0, 0))
        self.assertIsNone(r["uar_delta_pp"])
        self.assertEqual(r["reason"], "zero_denominator")

    def test_without_transition_report(self):
        f = helpers.Reports()
        f.setUp()
        self.addCleanup(f.doCleanups)
        with patch(
            "utils.experiment.scoring.pad_transitions.clip", side_effect=AssertionError
        ):
            p = f.run_reports(["C0", "C1", "C2", "C4", "C5", "C6"], ["alarms"])
        self.assertFalse((p.parent / "transitions.json").exists())
        r = read(p.parent / "alarms.json")
        self.assertEqual(len(r["rounds"]), 16)
        for x in r["rounds"]:
            self.assertEqual(
                x["total"]["points"], x["rates"]["B"]["uar"]["denominator"]
            )

    def test_same_pair_standalone_joint_and_input_failure(self):
        f = helpers.Reports()
        f.setUp()
        self.addCleanup(f.doCleanups)
        names = ("metrics", "transitions", "alarms")
        p = f.run_reports(["C0", "C1", "C2", "C4", "C5", "C6"], names)
        report = read(p)
        a, b = (Path(report["runs"][k]["run"]) for k in "AB")
        for name in names:
            solo = f.f.score(a, "--pair-with", b, "--pad-report", name)
            self.assertEqual(read(solo)["reports"][name], report["reports"][name])

        def omitted(member, a, b, truth):
            data = original(member, a, b, truth)
            data["cells"][0][3] += 1
            return data

        original = bg.clip
        with patch.object(bg, "clip", omitted):
            bad = f.f.score(
                a,
                "--pair-with",
                b,
                "--pad-report",
                "metrics",
                "--pad-report",
                "alarms",
                blocked="Structural zero conflict",
            )
        self.assertEqual(read(bad)["report_state"], "input_error")
        self.assertNotIn("reports", read(bad))
        self.assertEqual(len(list(bad.parent.rglob("pairs.json"))), 4)

    def test_verify_explicit_missing_excludes_empty_and_nonfinite(self):
        from utils.experiment.scoring import pad

        xy = np.zeros((20, 2, 17, 2))
        xy[8, 0, 10] = (np.nan, 0)
        xy[5, 0, 10] = (7, 9)
        observed = np.any(xy > 0, axis=-1)
        public = dict(xy=xy, observed=observed, occupied=np.array([True, False]))
        expected = np.zeros_like(observed)
        expected[:, 0] = True
        expected[[5, 8], 0, 10] = False
        sealed = dict(explicit_missing=expected, nonfinite=np.isnan(xy).any(-1))
        pad.verify_missing(public, sealed, "clip")
        for point in ((4, 0, 10), (5, 0, 10), (8, 0, 10), (8, 1, 10)):
            wrong = expected.copy()
            wrong[point] ^= True
            with self.assertRaisesRegex(ValueError, "explicit_missing"):
                pad.verify_missing(public, dict(sealed, explicit_missing=wrong), "clip")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            pad.verify_missing(
                public, dict(sealed, nonfinite=~sealed["nonfinite"]), "clip"
            )

    def test_paired_missing_and_equally_sized_detail_corruption(self):
        from tests.test_input_batches import InputBatches
        from tests.test_pad_verify import VerifyPAD, fingerprint, pad_cli
        from utils.experiment.predict import pad

        data = InputBatches()
        data.setUp()
        self.addCleanup(data.doCleanups)
        data.xy[:, 7] = data.xy[:, 0]
        data.xy[:, 0] = 0
        data.xy[[4, 8], 7, 10] = 0
        data.xy[6, 7, 10, 0] += 100
        data.as_test((100,))
        data.start("C0", stage="--missing-manifests")
        batch_data = data.batch(["C0"], data.ref)
        f = VerifyPAD()
        f.receipt = next(data.base.rglob(fingerprint(batch_data) + ".json"))
        f.cfg = data.base / "pad.yaml"
        ticket = f.prepare("C0")

        def seal(name):
            a = f.cli(
                pad_cli.predict,
                "--pad",
                ticket,
                "--pad-scheme",
                "A",
                "--run-name",
                name + "a",
            )
            return a, f.predict(ticket, name + "b")

        def score(pair, error=None):
            a, b = pair
            path = f.score(a, "--pair-with", b, "--pad-report", "alarms", blocked=error)
            result = read(path)
            if error:
                self.assertEqual(result["report_state"], "input_error")
                self.assertNotIn("reports", result)
            return result

        def omit(detector):
            def broken(*args, **kwargs):
                z = detector(*args, **kwargs)
                mask = z["explicit_missing"].copy()
                mask[4, 7, 10] = False
                return dict(z, explicit_missing=mask)

            return broken

        with (
            patch.object(pad, "baseline", omit(pad.baseline)),
            patch.object(pad, "trace", omit(pad.trace)),
        ):
            wrong = seal("omitted")
        with self.subTest(field="both omitted"):
            score(wrong, "explicit_missing")

        good = seal("normal")
        clean = score(good)
        self.assertEqual(
            clean["members"][0]["analysis"]["alarms"]["changes"][0]["nearest"],
            [[4, "native"], [8, "native"]],
        )
        original = bg.clip

        def broken(*args):
            result = original(*args)
            result["changes"][0].update(changes)
            return result

        for changes in (
            dict(nearest=[[8, "native"]]),
            dict(nearest=[[4, "injected"], [8, "native"]]),
            dict(person=0),
            dict(joint=9),
            dict(part="head"),
            dict(frame=7),
            dict(distance=1),
            dict(source_frame=0),
            dict(gap="no_gap"),
        ):
            with self.subTest(changes=changes), patch.object(bg, "clip", broken):
                score(good, "Alarm change")
        self.assertEqual(score(good)["members"], clean["members"])
        self.assertEqual(len(list(good[0].parents[1].glob("pairs/*/pairs.json"))), 2)
