"""V02 只核对合成 Verify。计时预期独立按批次数和虚拟时钟脚本手算。"""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from utils.io import read, save, sha
from utils.experiment import ofmr_cli, recognition_contract as rc
from utils.experiment.inputs.build import fingerprint as fp
from utils.experiment.mpgcn_verify import version
from utils.experiment.scoring import presentation_timing as presentation
from utils.experiment.scoring import recognition_matrix, timing_events as timing


def small():
    return dict(
        batch_size=2,
        rounds=[dict(piece="demo", draw=1, input_id="input", members=["a", "b"])],
    )


class Windows(unittest.TestCase):
    def test_external_clock_and_pipeline(self):
        plan = small()
        log = []
        ns = iter([5, 15, 16, 30, 40, 48, 60, 100])

        def tick():
            log.append("read")
            return next(ns)

        def sync(batch, metric, side):
            log.append(side)
            return True

        def prepare(batch, integrated):
            log.append("input")
            return "perturbed"

        def perform(batch, integrated, step, value):
            expected, result = {
                "repair": ("perturbed", "pose+mask"),
                "feature_and_mask": ("pose+mask", "JVBM"),
                "inference": ("JVBM", "prediction"),
            }[step]
            self.assertEqual(value, expected)
            log.append(step)
            return result, batch.origins(integrated)

        rows = timing.capture(
            plan, clock_ns=tick, synchronize=sync, prepare=prepare, perform=perform
        )
        self.assertEqual(
            log,
            [
                "input",
                "before",
                "read",
                "repair",
                "after",
                "read",
                "before",
                "read",
                "feature_and_mask",
                "after",
                "read",
                "before",
                "read",
                "inference",
                "after",
                "read",
                "input",
                "before",
                "read",
                "repair",
                "feature_and_mask",
                "inference",
                "after",
                "read",
            ],
        )
        result = timing.summarize(plan, rows)
        self.assertEqual(
            result["rounds"][0]["total_ns"],
            dict(
                repair_ms=10, feature_and_mask_ms=14, inference_ms=8, end_to_end_ms=40
            ),
        )
        self.assertIsNone(result["per_clip_ms"]["end_to_end_ms"]["sd"])

    def test_capture_snapshots_per_step(self):
        shared = []

        def perform(batch, full, step, value):
            shared[:] = batch.origins(full)
            if full and step == "repair":
                shared[1] = shared[0]
            return value, shared

        clock = timing.SyntheticClock()
        with self.assertRaisesRegex(ValueError, "repair slot 1"):
            timing.capture(
                small(),
                clock_ns=clock.read,
                synchronize=clock.synchronize,
                prepare=lambda b, full: None,
                perform=perform,
            )

    def test_capture_does_not_treat_mapping_keys_as_output_owners(self):
        def perform(batch, full, step, value):
            a, b = batch.origins(full)
            return value, {a: a, b: a}

        clock = timing.SyntheticClock()
        with self.assertRaisesRegex(ValueError, "owners"):
            timing.capture(
                small(),
                clock_ns=clock.read,
                synchronize=clock.synchronize,
                prepare=lambda b, full: None,
                perform=perform,
            )

    def test_replay_requires_arrays(self):
        plan = small()
        for field in ("batches", "timers", "operations", "owners"):
            for kind in ("tuple", "dict"):
                events = timing.simulate(plan)
                row = events["batches"][0]
                timer = row["timers"][0]
                op = timer["operations"][0]
                parent = {
                    "batches": events,
                    "timers": row,
                    "operations": timer,
                    "owners": op,
                }[field]
                values = parent[field]
                if kind == "tuple":
                    parent[field] = tuple(values)
                elif field == "owners":
                    a, b = values
                    parent[field] = {a: a, b: a}
                else:
                    parent[field] = dict(enumerate(values))
                with (
                    self.subTest(field=field, kind=kind),
                    self.assertRaisesRegex(ValueError, field),
                ):
                    timing.verify(plan, events)

    def test_probe_must_acknowledge_each_boundary(self):
        for missing in ("before", "after"):
            with (
                self.subTest(missing=missing),
                self.assertRaisesRegex(ValueError, "sync"),
            ):
                timing.capture(
                    small(),
                    clock_ns=lambda: 5,
                    synchronize=lambda b, k, side: side != missing,
                    prepare=lambda b, full: b.origins(full),
                    perform=lambda b, full, k, data: (data, data),
                )

    def test_reject_wrong_window_members_and_identity(self):
        plan = small()
        events = timing.simulate(plan)
        for name, mutate in {
            "missing": lambda r: r["batch"].update(members=["a"]),
            "same size": lambda r: r["batch"].update(members=["a", "c"]),
            "padding": lambda r: r["batch"].update(padding=1),
            "draw": lambda r: r["batch"].update(draw=2),
            "reuse": lambda r: r["timers"][0]["operations"][0].update(
                owners=["demo/split/a"] * 2
            ),
            "lost sync": lambda r: r["timers"][0].pop("sync_after"),
            "overlap": lambda r: r["timers"][2].update(start_ns=0),
            "injected IO": lambda r: r["timers"][1]["operations"][0].update(
                step="file_io"
            ),
            "sum": lambda r: r["timers"][3].update(method="sum"),
            "no full": lambda r: r["timers"].pop(),
        }.items():
            bad = deepcopy(events)
            mutate(bad["batches"][0])
            with self.subTest(name=name), self.assertRaises(ValueError):
                timing.verify(plan, bad)
        for changed in (
            dict(formal_eligible=True),
            dict(measured=True),
            dict(mode="Formal"),
            dict(batches=[]),
            dict(policy={"cache": "on"}),
            dict(plan_sha256=fp("foreign")),
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                timing.verify(plan, events | changed)
        timers = events["batches"][0]["timers"]
        total = sum(t["end_ns"] - t["start_ns"] for t in timers[:3])
        timers[-1]["end_ns"] = timers[-1]["start_ns"] + total
        with self.assertRaisesRegex(ValueError, "end_to_end_ms"):
            timing.verify(plan, events)

    def test_draws_have_equal_weight(self):
        plan = small()
        plan["rounds"].append(
            dict(piece="second", draw=2, input_id="next", members=["z"])
        )
        result = timing.verify(plan, timing.simulate(plan))
        self.assertEqual(
            result["per_clip_ms"]["repair_ms"]["mean"], (20500 / 2 + 40500) / 2e6
        )


def fixture(root):
    """仅构建测试所需的交接字段。不执行任何上游预测或评分。"""
    members = list(rc.tokens())
    assignment = [i % 4 for i in range(len(members))]
    refs = dict(
        model=dict(parameters=fp(0), buffers=fp(1)),
        ticket_sha256=fp("ticket"),
        members_sha256=fp(members),
        pieces={},
    )
    levels = dict(
        schema="atsr.mpgcn.verify.v1",
        ok=True,
        scope="synthetic",
        mode="Verify",
        formal=False,
        formal_eligible=False,
        members=99 * len(members),
        pieces=99,
    )
    common = dict(seal_sha256=fp("seal"), grant_sha256=fp("grant"))
    prediction = dict(
        **levels,
        **common,
        entry="--predict-comparison",
        environment=dict(numpy="a", torch="b", python="c", platform="test"),
        model_sha256=fp([refs["model"]] * 2),
    )
    chain = dict(
        schema="atsr.verify.chain.v1",
        members=members,
        assignment=assignment,
        pieces={},
        owners={},
        levels=[prediction],
        version=version("utils/experiment/scoring/recognition_chain.py"),
    )
    rounds, records = [], {}
    for draw in (1, 2, 3):
        name = f"AT-SR:C5:{draw}"
        templates = [fp([name, i]) for i in range(4)]
        calls = [fp(i) for i in templates]
        refs["pieces"][name] = dict(
            job=fp(name), source=fp(draw), templates=templates, calls=calls
        )
        chain["pieces"][name] = templates
        chain["owners"].update({i: dict(call=fp(i)) for i in templates})
        records[name] = [dict(case=templates[i]) for i in assignment]
        rounds.append(dict(draw=draw, raw=f"Unrepaired:C5:{draw}", full=name))
    save(root / "chain.json", chain)
    common["binding_sha256"] = fp("binding")
    base = dict(
        **common,
        mode="synthetic-Verify",
        formal_eligible=False,
        classes=list(rc.CLASSES),
    )
    intervals = dict(
        **base,
        schema="atsr.recognition.synthetic.comparison.intervals.v1",
        draw_order=[1, 2, 3],
        sources=dict(**refs, assignment=assignment),
    )
    save(root / "intervals.json", intervals)
    handoff = recognition_matrix.handoff(
        prediction,
        dict(
            version=dict(
                network=dict(
                    network="author-mpgcn-initialized-untrained",
                    batch_size=16,
                    backend=dict(
                        device="cpu",
                        dtype="float32",
                        threads=1,
                        numpy="a",
                        torch="b",
                        python="c",
                    ),
                )
            ),
            grant=dict(admission_sha256=fp("admission")),
        ),
    )
    report = dict(
        **base,
        schema="atsr.recognition.synthetic.comparison.v1",
        version=version("utils/experiment/scoring/recognition_matrix.py"),
        chain_sha256=sha(root / "chain.json"),
        intervals_sha256=sha(root / "intervals.json"),
        table64=handoff,
        members=members,
        assignment=assignment,
        roster=rc.roster(),
        table62_sources=refs,
        table59a=dict(C5=dict(rounds=rounds)),
        records=records,
        table62=[dict(rounds=[dict(templates=[0])])],
        proof=[1],
        c0=[1],
        gaps=[1],
        association=[1],
        table59b=[1],
        table60=[1],
        table61=[1],
        figure_sources=[1],
    )
    save(root / "report.json", report)
    source = root / "verification.json"
    save(
        source,
        dict(
            **levels,
            entry="--score-recognition-matrix",
            forward_calls=0,
            report_sha256=sha(root / "report.json"),
            chain_sha256=report["chain_sha256"],
            intervals=dict(**common, report_sha256=report["intervals_sha256"]),
        ),
    )
    return source


class Matrix(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.source = fixture(self.root)
        self.pin = sha(self.source)

    def run_cli(self, *args):
        argv = [
            "atsr-score",
            "--verify-presentation-timing",
            str(self.source),
            "--receipt-sha256",
            self.pin,
            "--output-root",
            str(self.root),
            *args,
        ]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as out:
            ofmr_cli.score()
        return read(out.getvalue().strip())

    def test_seal_wire_identity_matches_saved_utf8(self):
        path = self.root / "wire.json"
        data = {"混合": ["a", 1.25, None], "a": False}
        save(path, data)
        self.assertEqual(presentation._wire_sha(data), sha(path))

    def test_preserve_unmeasured_and_replay(self):
        initial = self.run_cli()
        baseline = read(initial["report"])
        original = read(self.root / "report.json")["table64"]
        self.assertEqual(baseline["table64"], original)
        self.assertIsNone(baseline["simulation"])
        self.assertIsNone(initial["events"])
        self.assertFalse(baseline["seal_rechecked"])
        self.assertIn("封存依据见原回执", Path(initial["table"]).read_text())
        self.assertEqual(original["stages"][1]["status"], "not_run")
        self.assertTrue(all(original["timing"][k] is None for k in timing.WINDOWS))
        demo = self.run_cli("--synthetic-clock")
        result = read(demo["report"])
        self.assertEqual(result["table64"], original)
        self.assertFalse(
            demo["measured"] or demo["formal_eligible"] or demo["forward_calls"]
        )
        tex = Path(demo["table"]).read_text()
        self.assertIn("未运行", tex)
        self.assertIn("非实测", tex)
        simulation = result["simulation"]
        self.assertEqual(len(simulation["rounds"]), 3)
        for draw, row in enumerate(simulation["rounds"], 1):
            self.assertEqual((row["n"], row["batches"], row["padding"]), (1337, 84, 7))
            self.assertEqual(row["last_batch"], dict(real=9, padding=7))
            self.assertEqual(
                row["total_ns"]["end_to_end_ms"], 84 * (960000 * draw + 500)
            )
        for k, w in zip(
            ("repair_ms", "feature_and_mask_ms", "inference_ms", "end_to_end_ms"),
            (1, 2, 3, 6),
        ):
            item = simulation["per_clip_ms"][k]
            expected = 84 * (320000 * w + 500) / 1337e6
            sd = 84 * 160000 * w / 1337e6
            self.assertAlmostEqual(item["mean"], expected)
            self.assertAlmostEqual(item["sd"], sd)
            self.assertIn(f" & 3 & {expected:.6f} & {sd:.6f}", tex)
        again = self.run_cli(
            "--events", demo["events"], "--events-sha256", demo["events_sha256"]
        )
        for k in ("report_sha256", "events_sha256", "table_sha256"):
            self.assertEqual(demo[k], again[k])
        self.assertEqual(sha(self.source), self.pin)

    def test_reject_wrong_anchor_and_corrupt_source(self):
        with self.assertRaisesRegex(ValueError, "digest"):
            presentation.read_matrix(self.source, fp("wrong"))
        path = self.root / "report.json"
        doc = read(path)
        doc["members"][77] = doc["members"][78]
        save(path, doc)
        with self.assertRaisesRegex(ValueError, "digest"):
            presentation.read_matrix(self.source, self.pin)
        # 反例另签副本，确保结构校验没有退化为只比散列。
        save(self.source, read(self.source) | dict(report_sha256=sha(path)))
        with self.assertRaisesRegex(ValueError, "index 77"):
            presentation.read_matrix(self.source, sha(self.source))

    def test_foreign_seal_and_damaged_round(self):
        with self.assertRaisesRegex(ValueError, "digest"):
            presentation.read_matrix(self.source, self.pin, self.root / "chain.json")
        path = self.root / "report.json"
        doc = read(path)
        doc["records"]["AT-SR:C5:2"][43] = doc["records"]["AT-SR:C5:1"][43]
        save(path, doc)
        save(self.source, read(self.source) | dict(report_sha256=sha(path)))
        with self.assertRaisesRegex(ValueError, "C5:2 index 43"):
            presentation.read_matrix(self.source, sha(self.source))

    def test_fabricated_duration_or_validation(self):
        path = self.root / "report.json"
        doc = read(path)
        for field in (
            "repair_ms",
            "inference_ms",
            "feature_and_mask_ms",
            "end_to_end_ms",
            "validation",
        ):
            bad = deepcopy(doc)
            if field == "validation":
                bad["table64"]["stages"][1]["status"] = "synthetic-Verify"
            else:
                bad["table64"]["timing"][field] = 0
            save(path, bad)
            save(self.source, read(self.source) | dict(report_sha256=sha(path)))
            with self.subTest(field=field), self.assertRaises(ValueError):
                presentation.read_matrix(self.source, sha(self.source))
