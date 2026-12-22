"""六组重放的独立小例，交集、分母和精度均可手算。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from utils.io import save, sha
from utils.experiment import presentation_replay as replay
from utils.experiment import presentation_replay_checks as checks
from utils.experiment.presentation_replay_guard import guarded


class Manifest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.spec = self.root / "sources.json"
        self.out = self.root / "out"
        self.entries = replay.engine.catalog()
        self.mapping = {
            uid: dict(receipt=f"{uid}/verification.json", receipt_sha256="a" * 64)
            for uid in self.entries
        }
        save(self.spec, self.mapping)
        self.pin = sha(self.spec)

    def parse(self):
        return replay.manifest(self.spec, sha(self.spec), self.out, self.entries)

    def test_exact_inventory(self):
        self.assertEqual(replay.inventory(self.entries)["kinds"], {"图": 17, "表": 20})
        self.assertEqual(set(self.parse()), set(self.entries))
        self.mapping["unexpected"] = self.mapping.pop("confusion-c5")
        save(self.spec, self.mapping)
        with self.assertRaisesRegex(ValueError, "confusion-c5"):
            self.parse()

    def test_independent_digest(self):
        self.spec.write_text("{}")
        with self.assertRaisesRegex(ValueError, "digest"):
            replay.manifest(self.spec, self.pin, self.out, self.entries)

    def test_reject_duplicate(self):
        self.spec.write_text('{"joint-sampling":null,"joint-sampling":null}')
        with self.assertRaises(ValueError):
            self.parse()

    def test_deny_extra_options(self):
        self.mapping["recognition-main"]["formal"] = True
        save(self.spec, self.mapping)
        with self.assertRaises(ValueError):
            self.parse()

    def test_destination(self):
        self.out = self.root / "recognition-main" / "outputs"
        with self.assertRaisesRegex(ValueError, "重叠"):
            self.parse()

    def test_guard(self):
        self.out.mkdir()
        source = self.root / "other"
        with guarded(self.out) as guard:
            save(self.out / "test.json", {})
            with self.assertRaisesRegex(RuntimeError, "outside_write"):
                source.write_text("unexpected")
            with self.assertRaisesRegex(RuntimeError, "upstream_score"):
                guard.find_spec("utils.experiment.scoring.sor_matched")
        self.assertFalse(source.exists())
        self.assertEqual(guard.report()["blocked"]["outside_write"], 1)
        self.assertEqual(guard.report()["blocked"]["upstream_score"], 1)

    def test_single_failure(self):
        self.out.mkdir()
        with guarded(self.out) as guard:
            job = self.parse()["joint-sampling"]
            result = replay.one(self.out, self.entries["joint-sampling"], job, guard)
        self.assertEqual(result["status"], "needs_source")
        self.assertEqual(guard.items, 0)

    def test_no_case_removes_reference(self):
        uid = "repair-predictions"
        d = self.root / uid
        d.mkdir()
        data = dict(
            rounds=[dict(condition=c, draw=i) for c in ("C5", "C6") for i in (1, 2, 3)],
            selection=dict(chosen=[], omitted={"corrected": "empty", "still_wrong": "empty"}),
            examples=[],
        )
        save(d / "detail.json", data)

        def check(reference):
            save(d / "caption.json", dict(reference=reference))
            item = dict(
                self.entries[uid],
                result=dict(
                    automatic=replay.OMITTED[uid],
                    files={uid + "/" + p.name: sha(p) for p in d.iterdir()},
                ),
            )
            return replay.inspect(self.root, item)

        self.assertIsNone(check(None)["reference"])
        with self.assertRaisesRegex(ValueError, "引用"):
            check("old label")
        data["rounds"].pop()
        save(d / "detail.json", data)
        with self.assertRaisesRegex(ValueError, "轮次"):
            check(None)

    def test_not_run_is_not_empty(self):
        selections = {
            name: dict(state="not_run", batches=[], chosen=None)
            for name in ("recovered_hit", "recovered_missed", "added", "loss")
        }
        with self.assertRaises(ValueError):
            replay.examples("detection-examples", dict(selection=selections, examples=[]))

    def test_partial(self):
        data = {
            name: dict(rounds=[dict(draw=i) for i in (1, 2, 3)], selected=chosen, reason=reason)
            for name, chosen, reason in [
                ("19a", dict(index=0), None),
                ("19b", None, "no_evaluable_component"),
            ]
        }
        self.assertEqual(replay.examples("missing-examples", data), {"19a": True, "19b": False})


class Intersection(unittest.TestCase):
    def test_different_sources(self):
        result = checks.split(
            dict(members=[dict(video=2, anchor=3)]), dict(roster=[["synthetic", 9, 10]]), "不同样本"
        )
        self.assertEqual(result["coincident_video_anchor"], 0)
        self.assertFalse(result["paired"])
        self.assertEqual(result["status"], "different_sources")

    def test_shared_key_wrong_value(self):
        member = dict(
            token="a",
            video=1,
            anchor=99,
            seed=4,
            condition="C5",
            draw=2,
            source_id="s",
            input_id="i",
            truth_id="t",
        )
        source = dict(source=dict(batch=dict(id="b", sha256="s")))
        candidate = dict(key=[1, 99, 2, 3, 4], scale=1, errors={"O-FB": 0.25}, alarm_index=0)
        point = dict(key=[2, 3, 4], scale=1, all_error=0.25, alarm_index=0, gain=0.5)
        a = dict(source=source, clips=[dict(member=member, points=[candidate])], level="receipt")
        b = dict(source=source, clips=[dict(member, points=[point])], level="receipt")
        self.assertEqual(checks.candidates(a, b)["candidates"], 1)
        point["all_error"] = 0.3
        with self.assertRaises(ValueError):
            checks.candidates(a, b)
        point["all_error"] = 0.25
        point["key"] = [2, 4, 3]
        with self.assertRaises(KeyError):
            checks.candidates(a, b)

    def test_endpoints_cancel_and_deduplicate(self):
        # 两个端点分别向左右移动 2 像素，等权填补后位移为零。后两点仍在同片段。
        a = dict(
            clip="first",
            key=[0, 3, 4],
            native=False,
            written=True,
            scales_valid=True,
            moved=[True, True],
            A=[2, 1],
            B=[(4 + 0) / 2, 1],
            changed=False,
        )
        b = dict(a, key=[0, 3, 5], B=[4.0, 1.0], changed=True)
        native = dict(b, key=[0, 3, 6], native=True)
        s = checks.point_scope([a, b, native])
        self.assertEqual((s["all_used"], s["all_changed"], s["cancelled"]), (3, 2, 1))
        self.assertEqual(
            (s["artificial_used"], s["artificial_changed"], s["changed_clip_occurrences"]),
            (2, 1, 1),
        )
        with self.assertRaises(ValueError):
            checks.point_scope([a, a])
        with self.assertRaises(ValueError):
            checks.point_scope([dict(a, changed=True)])

    def test_construction_vs_network(self):
        p = dict(
            clip="first",
            key=[0, 0, 1, 1],
            pre=128.0,
            post=128.000002,
            dependent=True,
            reference_valid=True,
            input=[128.0, 128.0],
        )
        masked = dict(p, key=[0, 0, 1, 2], post=0.0, input=[128.0, 0.0])
        same = dict(p, key=[0, 0, 1, 3], pre=0.0, post=0.0, input=[0.0, 0.0], reference_valid=False)
        x = checks.component_scope([p, masked, same])
        self.assertEqual((x["dependent"], x["eligible"]), (3, 2))
        self.assertEqual((x["float64_changed"], x["float32_changed"]), (2, 1))
        with self.assertRaises(ValueError):
            checks.component_scope([dict(p, input=[128.0, 128.000002])])
        with self.assertRaises(ValueError):
            checks.component_scope([masked, masked])
