import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from utils.experiment import recognition_execution as execution
from utils.experiment.inputs.build import fingerprint as fp
from utils.experiment.scoring import recognition_comparison as cmp
from utils.io import now


def prediction():
    root = Path("/synthetic")
    folder = root / "mpgcn" / "Verify" / uuid4().hex
    source = folder / "seal.json"
    grant = fp("grant")
    command = [
        "--predict-comparison",
        "grant.json",
        "--grant-sha256",
        grant,
        "--output-root",
        str(root),
    ]
    doc = dict(
        grant=dict(key=grant),
        ticket=dict(jobs={"a": {}}, members=["m"]),
        batches=[dict(padding=1, keys=["k"], method="m")],
        computed=["k"],
        reused=[],
        previous=None,
        before={"parameters": fp(1)},
        after={"parameters": fp(1)},
        version={"network": {"batch_size": 2}},
        cases=dict(
            k=dict(
                method="m",
                input="i",
                tensor="t",
                scores=[0.0],
                prediction=0,
                checks={},
                call="b",
            )
        ),
    )
    metadata = dict(
        schema="atsr.mpgcn.verify.v1",
        mode="Verify",
        formal=False,
        entry=command[0],
        scope="synthetic",
        command=command,
        time=now(),
        environment=execution.environment(),
        ok=True,
    )
    with patch.object(sys, "argv", ["atsr-predict", *command]):
        doc["execution"] = execution.stamp(doc, folder)
    return doc, dict(metadata, **execution.receipt(doc, source, fp(doc), grant))


class Replay(unittest.TestCase):
    def test_independent_even_with_equal_values(self):
        doc, _ = prediction()
        other, run = prediction()

        def replay():
            with (
                patch.object(cmp.windows, "document", return_value=run),
                patch.object(cmp, "verify", return_value=(other, {})),
            ):
                return cmp.replay(
                    Path("/copy/seal.json"),
                    doc,
                    Path(run["seal"]).with_name("verification.json"),
                    fp(run),
                    fp("grant"),
                )

        self.assertIsNotNone(replay())
        doc["execution"] = deepcopy(other["execution"])
        with self.assertRaises(ValueError):
            replay()
        del doc["execution"]
        with self.assertRaises(ValueError):
            replay()

    def test_replay_failure_precedes_labels(self):
        from utils.experiment.scoring import recognition_association, recognition_62

        doc, run = prediction()
        for module in cmp, recognition_association, recognition_62:
            with (
                self.subTest(module=module),
                patch.object(cmp, "verify", return_value=(doc, {})),
                patch.object(cmp.windows, "document", return_value=run),
                patch.object(cmp, "join", side_effect=AssertionError("labels")) as read,
            ):
                with self.assertRaisesRegex(ValueError, "Same prediction"):
                    module.score(
                        Path("/copy/seal.json"),
                        seal_sha256=fp(doc),
                        grant_sha256=fp("grant"),
                        binding=None,
                        out=None,
                        replay_receipt=Path(run["seal"]).with_name("verification.json"),
                        replay_sha256=fp(run),
                    )
                read.assert_not_called()

    def test_bound_metadata(self):
        doc, run = prediction()

        def verify(r):
            execution.check_receipt(doc, r, fp("grant"))

        verify(run)
        for k in run:
            with self.subTest(missing=k), self.assertRaises(ValueError):
                verify({n: v for n, v in run.items() if n != k})
        for field, replacement in dict(
            mode="Formal",
            scope="unknown",
            schema="0",
            ok=1,
            formal=0,
            formal_eligible=0,
            execution_id=uuid4().hex,
            padding=1.0,
            pieces=2,
            computed=2,
            calls=2,
            model_sha256=fp(0),
            batches_sha256=fp(0),
            time="yesterday",
            command=run["command"] + ["--previous", "foo"],
            environment={},
            extra=1,
        ).items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify(dict(run, **{field: replacement}))
        for field in ("before", "after", "computed", "batches", "version"):
            altered = dict(doc)
            altered[field] = {}
            with self.subTest(field=field), self.assertRaises(ValueError):
                execution.check(altered)
