"""B2 approval is a separate dependency from fixture weights and uniform sampling."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from utils.experiment.inputs import research, batch_evidence
from utils.experiment.inputs.build import fingerprint
from utils.io import save, sha


class RegisteredWeights(unittest.TestCase):
    def test_registered_routes(self):
        opts = dict(mode="Verify", validation_receipt="v.json")
        research.independent(["C3", "C4", "C12"], opts)
        for field in ("fixture_weights", "selection_probe"):
            with self.assertRaises(ValueError):
                research.independent(["C3"], dict(opts, **{field: "sample"}))
        for mode in ("Debug", "Formal"):
            with self.assertRaises(ValueError):
                research.independent(["C3"], dict(opts, mode=mode))
        research.independent(["C0", "C1", "C2", "C13", "C14"], {})
        with self.assertRaises(ValueError):
            research.independent(["C3"], {})

    def test_joint_order_precision_and_estimate(self):
        from utils.experiment.inputs.b2 import checked_choice
        from utils.experiment.inputs.feasibility import choice

        names = ["x", "y"]
        level = dict(
            level="P99.9",
            threshold=0.71,
            counts=[3, 3],
            exceed=[1, 2],
            frequencies=[1 / 3, 2 / 3],
            weights=[1 / 3, 2 / 3],
        )
        selected = choice(level, names)
        evidence = dict(choices=[selected], levels=[level])
        self.assertEqual(checked_choice(evidence, selected, names), selected)
        for override in (
            dict(weights=[0.33, 0.67]),
            dict(joints=names[::-1]),
            dict(estimate="loo"),
            dict(weights_id="wrong"),
            dict(threshold=0.710001),
        ):
            with self.assertRaises(ValueError):
                checked_choice(evidence, dict(selected, **override), names)

    def test_authentic_receipt_and_bytes_both_required(self):
        from utils.experiment.inputs.b2 import registered

        with TemporaryDirectory() as name:
            folder = Path(name) / "decision"
            folder.mkdir()
            body = dict(
                state="frozen", ok=True, mode="Verify", formal=False, synthetic=False
            )
            obj = folder / (fingerprint(body) + ".json")
            save(obj, body)
            receipt = dict(artifact=str(obj), sha256=sha(obj), ok=True)
            ref = folder / (fingerprint(receipt) + ".json")
            save(ref, receipt)
            anchor = sha(ref)
            self.assertEqual(registered(ref, anchor, "decision", "frozen")[1], body)
            for key, value in [
                ("synthetic", True),
                ("formal", True),
                ("state", "paused"),
                ("mode", "Formal"),
            ]:
                modified = dict(body, **{key: value})
                alt = folder / (fingerprint(modified) + ".json")
                save(alt, modified)
                new = dict(receipt, artifact=str(alt), sha256=sha(alt))
                other = folder / (fingerprint(new) + ".json")
                save(other, new)
                for expected in (anchor, sha(other)):
                    with self.assertRaises(ValueError):
                        registered(other, expected, "decision", "frozen")
            obj.write_text(json.dumps(body))
            with self.assertRaises(ValueError):
                registered(ref, anchor, "decision", "frozen")

    def test_only_full_pairs_support_real_figure(self):
        for n, groups, paired, expected in [
            (1, ["weighted", "uniform"], 3, False),
            (1337, ["weighted"], 0, False),
            (1337, ["weighted", "uniform"], 0, False),
            (1337, ["weighted", "uniform"], 4011, True),
        ]:
            report: dict = dict(
                scope="registered-Verify",
                gates={},
                plan=dict(clips=n, protocol_clips=1337, conditions=["C4", "C13"]),
                evidence=dict(cases=batch_evidence.catalog(None)["cases"]),
                actual=dict(experiments={}),
            )
            rows = {g: dict(rounds=[dict(members=n)] * 3) for g in groups}
            body = dict(
                inputs=[],
                distribution=rows,
                pairs=[{}] * paired,
                audit=dict(masks=[], selections=[], directions=[]),
            )
            batch_evidence.record_checks(report, body)
            self.assertEqual(report["checks"]["complete_figure16"], expected)
            self.assertEqual(
                report["evidence"]["cases"]["T24"]["state"] == "verified", expected
            )

    def test_human_inventory_is_scoped_and_independent_of_ball_and_labels(self):
        from types import SimpleNamespace
        from utils.readers.registry import check_b2_inventory

        with TemporaryDirectory() as name:
            root = Path(name)
            roster = {"train": ["0-100"], "validation": ["2-100"], "test": ["4-200"]}
            hashes = {"joints/0/100.pickle": "h", "joints/2/100.pickle": "v"}
            src = SimpleNamespace(
                root=root, registry=dict(roster=roster, hashes=hashes)
            )
            for file in hashes:
                (root / file).parent.mkdir(parents=True)
                (root / file).touch()

            def check(split):
                check_b2_inventory("volleyball_hrnet", src, split)

            check("train")
            check("validation")
            extra = root / "joints/0/200.pickle"
            extra.touch()
            with self.assertRaisesRegex(ValueError, "0-200"):
                check("train")
            check("validation")
            extra.unlink()
            roster["test"].append("2-300")
            with self.assertRaisesRegex(ValueError, "overlap"):
                check("validation")
            roster["test"].pop()
            (root / "joints/2/100.pickle").unlink()
            with self.assertRaisesRegex(ValueError, "2-100"):
                check("validation")
            check("train")
            hashes["joints/0/200.pickle"] = "extra"
            with self.assertRaisesRegex(ValueError, "0-200"):
                check("train")
