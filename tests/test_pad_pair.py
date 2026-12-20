"""#41 同一 P0 合成批次的独立封存、配对、首差与失效测试。"""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tests import test_pad_verify as fixtures
from utils.experiment import pad_cli
from utils.io import read, save, sha


class PairedPAD(TestCase):
    def setUp(self):
        self.f = fixtures.VerifyPAD()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.cli = self.f.cli

    def predict(self, ticket, scheme, name, blocked=None):
        return self.cli(
            pad_cli.predict,
            "--pad",
            ticket,
            "--run-name",
            name,
            "--pad-scheme",
            scheme,
            blocked=blocked,
        )

    def join(self, a, b, blocked=None):
        return self.cli(
            pad_cli.score,
            a,
            "--pad",
            a.parent.parent / "private.json",
            "--pair-with",
            b,
            blocked=blocked,
        )

    def test_all_conditions_rerun_and_summary(self):
        t = self.f.prepare("C0", "C1", "C2", "C4", "C5", "C6")
        b = self.f.predict(t)
        a = self.predict(t, "A", "baseline")
        q = self.predict(t, "A", "repeat")
        self.assertEqual(read(a / "predictions.json"), read(q / "predictions.json"))
        self.assertEqual(read(self.f.score(q))["detector"]["scheme"], "A")
        with (
            patch(
                "utils.experiment.predict.pad_baseline.baseline",
                side_effect=AssertionError,
            ),
            patch(
                "utils.experiment.predict.pad_trace.detect_window",
                side_effect=AssertionError,
            ),
        ):
            file = self.join(a, b)
            result = read(file)
            self.assertEqual(result["actual"], 32)
            self.assertEqual(result["coverage"], read(self.join(q, b))["coverage"])
        for m in result["members"]:
            if m["condition"] in ("C0", "C4"):
                self.assertEqual(m["group"], "complete")
                self.assertEqual(m["check"], "matched")
            else:
                self.assertEqual(m["check"], "not_applicable")
            with np.load(file.parent / m["details"]) as point:
                self.assertEqual(sha(file.parent / m["details"]), m["sha256"])
                self.assertEqual(point["eligibility"].shape, (16, 12, 17))
                self.assertTrue((point["eligibility"][:, 1:] == 255).all())
                self.assertEqual(point["token"].item(), m["token"])
        self.assertEqual(sum(m["check"] == "matched" for m in result["members"]), 8)

    def test_missing_duplicate_replacement_or_wrong_scheme_never_opens_truth(self):
        t = self.f.prepare("C0", "C4")
        a = self.predict(t, "A", "a")
        b = self.predict(t, "B", "b")
        c = self.predict(self.f.prepare("C5"), "B", "c")
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            self.join(a, a, blocked="PAD")
            self.join(b, a, blocked="PAD")
            self.join(a, c, blocked="PAD")
            for first, second in ((a, b), (b, a)):
                p, q, *_ = sorted(first.glob("*.npz"))
                old = q.read_bytes()
                for content in (None, p.read_bytes(), (second / q.name).read_bytes()):
                    if content is None:
                        q.unlink()
                    else:
                        q.write_bytes(content)
                    self.join(a, b, blocked="PAD")
                    q.write_bytes(old)
                index = first / "predictions.json"
                original = index.read_bytes()
                rows = read(index)
                rows[-1] = rows[0]
                save(index, rows)
                self.join(a, b, blocked="PAD")
                index.write_bytes(original)

    def test_nonfinite_or_empty_group_has_no_equality_claim(self):
        from utils.experiment.scoring.pad_pair import classify

        for slots, finite, common, expected in [
            ([0, 0], True, 0, ("empty", "no_original_observations")),
            ([340, 0], True, 0, ("complete", "no_comparable_centres")),
            ([340, 339], True, 3, ("native_missing", "separate")),
            ([340, 340], False, 0, ("nonfinite", "nonfinite_input")),
            ([340, 0], True, 5, ("complete", "matched")),
        ]:
            self.assertEqual(classify("C4", slots, finite, common), expected)

    def test_fault_at_one_complete_centre_stops_publication(self):
        from utils.experiment.predict.pad_baseline import baseline

        def bad(*args, **kwargs):
            data = baseline(*args, **kwargs)
            data["score"][0, 0, 10] += 0.125
            return data

        t = self.f.prepare("C0")
        with patch("utils.experiment.predict.pad.baseline", bad):
            a = self.predict(t, "A", "a")
        b = self.predict(t, "B", "b")
        failure = self.join(a, b, blocked="score")
        item = read(failure)
        self.assertFalse(item["ok"])
        self.assertEqual(item["difference"]["window_frame"], 2)
        self.assertEqual(item["difference"]["person"], 0)
        self.assertEqual(item["difference"]["joint"], 10)
        self.assertEqual(
            item["difference"]["source_frame"], item["difference"]["anchor"] - 8
        )
        self.assertFalse(any(failure.parent.rglob("pairs.json")))

    def test_baseline_private_read_blocked(self):
        t = self.f.prepare("C5")
        with patch(
            "utils.experiment.predict.pad.baseline",
            side_effect=lambda *args, **kwargs: (
                t.parent.parent / "private.json"
            ).read_bytes(),
        ):
            failed = self.predict(t, "A", "bad", blocked="outside observable")
        self.assertFalse(read(failed)["ok"])

    def test_group_from_original_people_survives_offset_and_missing_ball(self):
        p = self.f.p
        p.root = p.base / "other-artifacts"
        p.options["artifacts"] = str(p.root)
        p.as_test((300, 400, 500, 600))
        roster = p.base / "sources.json"
        manifest = read(roster)
        for row in manifest["roster"]["test"]:
            path = p.base / row["file"]
            with np.load(path) as src:
                data = dict(src)
            data["ball"][:] = 0
            if row["anchor"] == 400:
                data["xy"][7, 0, 10] = 0
            elif row["anchor"] == 500:
                data["xy"][:] = 0
            elif row["anchor"] == 600:
                data["xy"][:, 0] = 100
            data["observed"] = (data["xy"] != 0).any(axis=-1)
            data["occupied"] = data["observed"].any(axis=(0, 2))
            np.savez(path, **data)
            row["sha256"] = sha(path)
        save(roster, manifest)
        p.start("C0", stage="--missing-manifests")
        c0 = p.ref
        p.start("C4")
        report = p.batch(["C0", "C4"], c0, p.ref)
        self.f.receipt = next(p.base.rglob(fixtures.fingerprint(report) + ".json"))
        ticket = self.f.prepare("C4", "C0")
        a = self.predict(ticket, "A", "a")
        b = self.predict(ticket, "B", "b")
        paired = read(self.join(a, b))
        self.assertEqual(paired["actual"], 16)
        for m in paired["members"]:
            anchor = m["anchor"]
            self.assertEqual(
                m["group"],
                {300: "complete", 400: "native_missing", 500: "empty", 600: "complete"}[
                    anchor
                ],
            )
            if anchor == 600 and m["condition"] == "C4":
                continue  # 人工偏移本身可能改变尺度可用性。
            self.assertEqual(
                m["check"],
                {
                    300: "matched",
                    400: "separate",
                    500: "no_original_observations",
                    600: "no_comparable_centres",
                }[anchor],
            )

    def test_axis_error_before_seal_still_rejected_before_truth(self):
        from utils.experiment.predict.pad import one

        ticket = self.f.prepare("C0")
        b = self.predict(ticket, "B", "full")

        def shifted(folder, item, out, scheme):
            row = one(folder, item, out, scheme)
            path = out / (row["token"] + ".npz")
            with np.load(path) as f:
                data = dict(f)
            data[axis] = data[axis][::-1]
            np.savez_compressed(path, **data)
            return dict(row, sha256=sha(path))

        with (
            patch("utils.experiment.predict.pad.one", shifted),
            patch(
                "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
            ),
        ):
            for axis in (
                "persons",
                "joints",
                "source_frames",
                "frames",
                "score_frames",
            ):
                with self.subTest(axis=axis):
                    a = self.predict(ticket, "A", axis)
                    failure = self.join(a, b, blocked="PAD")
                    self.assertEqual(read(failure)["checking"], "A")

    def test_sealed_other_round_under_same_filename_blocks_pair(self):
        from utils.experiment.predict.pad import one

        ticket = self.f.prepare("C4")
        private = read(ticket.parent.parent / "private.json")
        same_clip = [m["token"] for m in private["members"] if m["anchor"] == 100]
        self.assertEqual(len(same_clip), 3)
        by_token = {i["token"]: i for i in read(ticket)["inputs"]}

        def switch(folder, item, out, scheme):
            row = one(folder, item, out, scheme)
            if item["token"] == same_clip[0]:
                with np.load(folder / (same_clip[1] + ".npz")) as other:
                    wrong = other["xy"]
                path = out / (item["token"] + ".npz")
                with np.load(path) as f:
                    data = dict(f)
                self.assertNotEqual(item["sha256"], by_token[same_clip[1]]["sha256"])
                self.assertFalse(np.array_equal(data["raw"], wrong))
                data["raw"] = wrong
                np.savez_compressed(path, **data)
                row["sha256"] = sha(path)
            return row

        a = self.predict(ticket, "A", "baseline")
        with patch("utils.experiment.predict.pad.one", switch):
            b = self.predict(ticket, "B", "swapped")
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            failure = self.join(a, b, blocked="Wrong raw")
            self.assertEqual(read(failure)["runs"]["B"]["current"], same_clip[0])

    def test_pair_ignores_only_condition_order_across_preparations(self):
        t1 = self.f.prepare("C0", "C4", "C5")
        t2 = self.f.prepare("C5", "C4", "C0")
        self.assertEqual(read(t1), read(t2))
        a = self.predict(t1, "A", "a")
        b = self.predict(t1, "B", "b")
        reverse = self.predict(t2, "B", "reverse")
        reversed_a = self.predict(t2, "A", "reversed-a")
        reference = read(self.join(a, b))
        reordered = read(self.join(a, reverse))
        self.assertEqual(reordered["actual"], 14)
        for k in ("members", "coverage"):
            self.assertEqual(reordered[k], reference[k])
        private = t2.parent.parent / "private.json"
        manifest = t2.parent.parent / "prepared.json"
        binding = read(private)
        with patch(
            "utils.experiment.scoring.pad.truth_arrays", side_effect=AssertionError
        ):
            for change in (
                dict(conditions=["C0", "C5", "C4", "C0"]),
                dict(conditions=["C0", "C4"]),
                dict(conditions=["C0", "C4", "C5", "C6"]),
                dict(batch_sha256="0" * 64),
                dict(mode="Formal"),
            ):
                with self.subTest(change=change):
                    save(
                        private, dict(binding, config=dict(binding["config"], **change))
                    )
                    save(manifest, dict(read(manifest), private_sha256=sha(private)))
                    self.join(a, reverse, blocked="PAD")
                    self.join(reversed_a, b, blocked="PAD")
