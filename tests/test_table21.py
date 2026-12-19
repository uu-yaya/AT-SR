"""表 21 从输入准备入口验收，夹具及原包登记共用 #28 的构造器。"""

from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import yaml

from tests import test_raw_audit
from utils.experiment.inputs.build import main
from utils.io import read, save, sha


class Table21(test_raw_audit.RawFixture):
    def report(self, failed=False):
        self.sources["hashes"] = {
            str(p.relative_to(self.raw)): sha(p)
            for p in self.raw.rglob("*")
            if p.is_file()
        }
        save(self.root / "sources.json", self.sources)
        cfg = self.root / "experiment.yaml"
        cfg.write_text(yaml.safe_dump(self.cfg))
        with redirect_stdout(StringIO()) as output:
            try:
                main(["--experiment", str(cfg), "--table21"])
            except SystemExit as e:
                if not failed:
                    raise
                self.assertEqual(e.code, 2)
        receipt = read(output.getvalue().strip())
        self.assertEqual(receipt["ok"], not failed)
        return read(receipt["artifact"])

    def test_joint_example(self):
        data = self.report()
        summary = data["table21"]["train"]
        h = summary["human"]
        self.assertEqual((h["S"], h["M"], h["O"], h["A"], h["F"]), (1, 4, 1339, 21, 0))
        self.assertEqual(h["slots"], [8, 2, 2])
        self.assertEqual(h["trajectories"], [66, 1, 1])
        self.assertEqual(summary["ball"]["missing_rate"], 1 / 20)
        self.assertEqual(h["bins"], [[1, 272, 272], [1, 271, 269], [2, 528, 528]])
        self.assertEqual(h["pairs"], [1271, 21, 948])
        self.assertEqual(h["motion"]["pixels"][10]["valid"], 55)
        self.assertEqual(h["motion"]["scaled_px"][10]["valid"], 36)
        self.assertEqual(summary["videos"]["1"]["human"], h)
        p = data["records"][0]["population"]
        self.assertEqual([p[k] for k in ("e", "N", "training_centers")], [528, 26, 797])
        with np.load(self.root / "shared" / p["detail"]) as f:
            self.assertEqual(f["E"].sum(), 528)
            self.assertEqual(f["estimate"].sum(), 797)
            self.assertTrue((f["D"][f["estimate"]] == 0).all())
            self.assertTrue(
                np.array_equal(
                    f["E"] & f["estimate"], f["T"] & (f["bins"][None, :, None] == 2)
                )
            )

    def rewrite(self):
        (self.raw / "videos/1/annotations.txt").unlink()
        self.write_clip()

    def test_equal_counts_substituted_member_and_lost_summary_are_detected(self):
        data = self.report()
        p = data["records"][0]["population"]
        path = self.root / "shared" / p["detail"]
        with np.load(path) as saved:
            arrays = dict(saved)
        arrays["E"][6, 0, 10] = False
        arrays["E"][6, 1, 10] = True
        np.savez_compressed(path, **arrays)
        damaged = self.report(failed=True)
        self.assertIn("population", damaged["records"][0]["errors"])
        self.assertIsNone(damaged["table21"]["train"]["human"])
        self.assertTrue(damaged["status"]["train"]["ball"])
        path.unlink()
        self.assertEqual(self.report(), data)
        for rpt in (self.root / "shared/Verify/table21").glob("*.json"):
            if read(rpt)["ok"]:
                data["table21"]["train"]["human"]["O"] -= 1
                save(rpt, data)
        with self.assertRaises(SystemExit):
            self.report()

    def test_unrun_and_bad_ball_do_not_suppress_human_statistics(self):
        (self.raw / "volleyball_ball_annotation/1/100.txt").unlink()
        data = self.report(failed=True)
        s = data["table21"]["train"]
        self.assertIsNone(s["ball"])
        self.assertEqual(s["human"]["M"], 4)
        self.assertEqual(s["checks"]["ball"]["failed_clips"], 1)
        self.assertEqual(data["table21"]["validation"]["state"], "not_run")

    def test_scale_boundary_native_gap_exclusion_and_extreme(self):
        self.pose[6, 0, 10, :2] = [10010, 20]
        self.pose[7, 0, 10, :2] = [3, 77]
        observed = self.pose[..., :2].any(-1)
        observed[7, 0, 10] = False
        self.sources["observed"] = {"1-100": observed.tolist()}
        self.rewrite()
        report = self.report()
        p = report["records"][0]["population"]
        self.assertEqual(p["max_deviation"]["D"], 1000)
        with np.load(self.root / "shared" / p["detail"]) as f:
            for t in (6, 8):
                self.assertTrue(f["E"][t, 0, 10])
                self.assertFalse(f["estimate"][t, 0, 10])
            self.assertFalse(f["E"][7, 0, 10])
            self.assertTrue(f["estimate"][5, 1, 10])
            self.assertFalse(f["E"][5, 1, 10])

    def test_empty_denominators_and_plan_rounding(self):
        self.pose[..., :2] = 0
        self.rewrite()
        data = self.report()
        self.assertIsNone(data["table21"]["train"]["human"]["native_rate"])
        self.assertEqual(
            data["records"][0]["population"]["zero_reason"], "no_observed_center"
        )
        self.pose[2, 0, 0, :2] = [1, 2]
        self.rewrite()
        self.assertEqual(
            self.report()["records"][0]["population"]["zero_reason"], "scale_excluded"
        )
        self.pose[0, 0, [5, 6], :2] = [1, 10]
        self.pose[0, 0, [11, 12], :2] = [1, 15]
        for e, n in [(9, 0), (10, 1)]:
            self.pose[2, 0, :e, :2] = [1, 2]
            self.rewrite()
            p = self.report()["records"][0]["population"]
            self.assertEqual((p["e"], p["N"]), (e, n))

    def test_unassigned_and_inventory_faults_have_separate_source_and_clip_counts(self):
        extra = self.raw / "joints/1/999.pickle"
        extra.write_bytes(b"unused")
        row = self.report(failed=True)["table21"]["train"]
        self.assertEqual(row["checks"]["human"]["failed_clips"], 0)
        self.assertEqual(row["checks"]["human"]["failed_sources"], 1)
        self.assertEqual(row["checks"]["paired"]["state"], "incomplete")
        self.assertIsNotNone(row["ball"])
        extra.unlink()
        extra = self.raw / "videos/55/annotations.txt"
        extra.parent.mkdir()
        extra.write_text("100.jpg l-pass\n")
        row = self.report(failed=True)["table21"]["train"]
        self.assertEqual(row["state"], "incomplete")
        self.assertEqual(row["checks"]["unassigned"]["failed_sources"], 1)
        self.assertEqual(row["checks"]["labels"]["state"], "incomplete")
        self.assertEqual(row["checks"]["labels"]["failed_clips"], 0)
        extra.unlink()
        self.labels.unlink()
        row = self.report(failed=True)["table21"]["train"]
        self.assertEqual(row["checks"]["labels"]["failed_sources"], 1)
        self.assertEqual(row["checks"]["labels"]["failed_clips"], 1)
        self.assertEqual(row["checks"]["paired"]["failed_clips"], 1)
        self.assertIsNotNone(row["human"])
        self.assertIsNotNone(row["ball"])

    def test_only_damaged_video_loses_its_ball_summary(self):
        self.sources["roster"]["train"].append("7-100")
        for folder, filename in (
            ("joints", "100.pickle"),
            ("videos", "annotations.txt"),
        ):
            target = self.raw / folder / "7" / filename
            target.parent.mkdir()
            target.write_bytes((self.raw / folder / "1" / filename).read_bytes())
        data = self.report(failed=True)
        train = data["table21"]["train"]
        self.assertIsNone(train["ball"])
        self.assertEqual(train["videos"]["1"]["ball"]["positions"], 20)
        self.assertEqual(train["videos"]["1"]["state"], "passed")
        self.assertEqual(train["videos"]["7"]["checks"]["ball"]["failed_clips"], 1)
        self.assertEqual(train["videos"]["7"]["human"]["S"], 1)
        self.assertIn("anatomy.py", data["statistics_code"])

    def test_recount_cannot_infer_window_from_truncated_ball(self):
        from utils.experiment.inputs.table21 import ball_summary

        with self.assertRaises(ValueError):
            ball_summary([dict(ball=[[1, 2]] * 19, missing_ball=[])])
