"""V12 只核分母、有效轮和完整性，合成数值不作为标定样本。"""

from unittest import TestCase

from utils.experiment.scoring.pad_transfer import video_report


def row(video, draw, hits, offsets):
    def rate(n, d):
        return dict(numerator=n, denominator=d)

    return dict(
        video=video,
        draw=draw,
        seed=draw,
        source_id=str(video),
        metrics={
            k: dict(
                cov=rate(80, 100),
                uar=rate(4, 100),
                rec=rate(hits, offsets),
                prec=rate(hits, hits + 4),
            )
            for k in ("G", "J")
        },
    )


def fixture(empty=0):
    c0 = [row(i, None, 0, 0) for i in range(16)]
    c4 = [
        row(i, d, int(i < 8), 1 if i < 8 else 0 if i == 15 and d <= empty else 9)
        for d in (1, 2, 3)
        for i in range(16)
    ]
    return c0, c4


class Transfer(TestCase):
    def test_v12(self):
        for empty in range(4):
            c0, c4 = fixture(empty)
            data = video_report(c0, c0, list(reversed(c4)), "test")["G"]
            self.assertEqual(data["lower_reference_pct"], 4)
            self.assertEqual(data["train"]["cov"]["value"], 0.8)
            self.assertEqual(data["train"]["uar"]["value"], 0.04)
            self.assertEqual(data["uar_minus_train_pp"], 0)
            self.assertEqual([v["video"] for v in data["videos"]], list(range(16)))
            r = data["videos"][-1]["rec_pct"]
            self.assertEqual(
                (r["valid"], r["mean"], r["sd"]),
                (3 - empty, 0 if empty < 3 else None, 0 if empty < 2 else None),
            )
            self.assertEqual(data["valid_videos"], "16/16" if empty < 3 else "15/16")
            for d, item in enumerate(data["pooled"], 1):
                self.assertEqual(item["draw"], d)
                self.assertEqual(item["rec"]["value"], 8 / 71 if d <= empty else 0.1)
            summary = data["between_videos_pct"]
            if empty == 3:
                self.assertEqual(r["reason"], "zero_denominator")
                self.assertIsNone(data["upper_reference_pct"])
                self.assertEqual(summary, dict(mean=None, sd=None, min=None, max=None))
            else:
                self.assertEqual(data["upper_reference_pct"], 50)
                self.assertAlmostEqual(summary["sd"], (40000 / 15) ** 0.5)
                self.assertEqual(
                    [summary[k] for k in ("mean", "min", "max")], [50, 0, 100]
                )

    def test_incomplete_wrong_pair_and_bad_counts(self):
        c0, c4 = fixture()
        for corrupt in (
            c4[:-1],
            c4[:-1] + [c4[0]],
            c4[:-1] + [dict(c4[-1], video=17)],
            c4[:-1] + [dict(c4[-1], seed=100)],
            c4[:-1] + [row(15, 3, 1, 0)],
        ):
            with self.assertRaises(ValueError):
                video_report(c0, c0, corrupt, "test")

    def test_v12_member_denominators_are_paired_before_pooling(self):
        for field in ("rec", "cov", "uar"):
            with self.subTest(field=field):
                c0, c4 = fixture(3)
                cell = c4[-1]["metrics"]["J"][field]
                cell["denominator"] += 9
                # 整轮汇集仍可保持不变，不得只核总数。
                if field == "rec":
                    c4[-2]["metrics"]["J"][field]["denominator"] -= 9
                with self.assertRaisesRegex(ValueError, field):
                    video_report(c0, c0, c4, "test")
        for training in (True, False):
            c0, c4 = fixture(0)
            train, _ = fixture(0)
            (train if training else c0)[0]["metrics"]["G"]["uar"]["denominator"] += 1
            with self.assertRaisesRegex(ValueError, "uar"):
                video_report(train, c0, c4, "test")
        c0, c4 = fixture(3)
        c4[0]["metrics"]["J"]["prec"]["denominator"] += 1
        c4[0]["metrics"]["J"]["rec"]["numerator"] = 0
        c4[0]["metrics"]["J"]["prec"]["numerator"] = 0
        output = video_report(c0, c0, c4, "test")
        self.assertEqual(output["J"]["valid_videos"], "15/16")

    def test_validation_has_no_test_reference(self):
        c0, c4 = fixture()
        data = video_report(c0, c0[:8], [r for r in c4 if r["video"] < 8], "validation")
        self.assertEqual(data["J"]["valid_videos"], "8/8")
        self.assertIsNone(data["G"]["upper_reference_pct"])
        self.assertEqual(data["J"]["lower_reference_pct"], 4)
