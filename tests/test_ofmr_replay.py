"""V15。独立合成 Verify 登记，复评分不得用预测填补任何缺件。"""

from contextlib import ExitStack, contextmanager
import unittest
from unittest.mock import patch

from tests import test_input_batches, test_ofmr_verify, test_pad_verify
from utils.experiment import ofmr_cli
from utils.experiment.inputs import ofmr_input
from utils.experiment.inputs.build import fingerprint
from utils.experiment.predict import (
    ofmr,
    ofmr_recovery,
    ofmr_upstream,
    pad_trace,
    rmfm,
    rmfm_stage,
    sor_gates,
    sor_candidates,
    sor_blce,
)
from utils.io import read, save, sha


@contextmanager
def no_predictions():
    """允许验算已存端点与构建评分专用 Fclean，禁用所有预测入口。"""
    with ExitStack() as stack:
        for module, names in (
            (ofmr_cli, ("predict", "inputs")),
            (ofmr_input, ("prepare",)),
            (ofmr_upstream, ("compute", "predict")),
            (pad_trace, ("trace",)),
            (sor_candidates, ("candidate_rows",)),
            (sor_blce, ("compute",)),
            (sor_gates, ("compute", "apply_offsets", "gate")),
            (ofmr_recovery, ("predict",)),
            (ofmr, ("recover", "restore_missing")),
            (rmfm_stage, ("predict",)),
            (rmfm, ("features", "mask_residual_features", "build_features")),
        ):
            for name in names:
                stack.enter_context(
                    patch.object(module, name, side_effect=AssertionError(name))
                )
        yield


class Replay(unittest.TestCase):
    def setUp(self):
        p = test_input_batches.InputBatches()
        p.setUp()
        self.addCleanup(p.doCleanups)
        p.as_test((100,))
        p.start("C0", "C1", "C2", stage="--missing-manifests")
        clean = p.ref
        p.start("C14", stage="--missing-manifests")
        whole = p.ref
        p.start("C5", "C6", "C7")
        self.batch = p.batch(["3.1", "3.2"], clean, whole, p.ref)
        self.directory = p.base.resolve()
        self.receipt = next(self.directory.rglob(fingerprint(self.batch) + ".json"))
        self.stage = test_ofmr_verify.Verify()
        self.stage.f = test_pad_verify.VerifyPAD()
        self.stage.f.cfg = p.cfg
        self.stage.request = dict(
            schema="atsr.ofmr.verify.v1",
            mode="Verify",
            scope="synthetic-Verify",
            adapter="volleyball_hrnet",
            split="test",
            draws=[1],
            batch_receipt=str(self.receipt),
            batch_sha256=sha(self.receipt),
        )

    def test_batch_mode_and_purpose(self):
        for change in (
            dict(mode="Formal"),
            dict(splits=["validation"]),
            dict(fixture="other.json"),
        ):
            with self.subTest(change=change):
                # 外层仍为 Verify，另存的上游回执自带有效摘要，内层登记用途却矛盾。
                doc = read(self.receipt)
                doc["config"]["p0"].update(change)
                other = self.directory / (fingerprint(doc) + ".json")
                save(other, doc)
                ticket = self.stage.stage(
                    batch_receipt=str(other), batch_sha256=sha(other), conditions=["C2"]
                )
                run = self.stage.issue(ticket)
                with no_predictions():
                    self.stage.rescore(run, blocked="P0 batch purpose")
        run = self.stage.issue(self.stage.stage(conditions=["C2"]))
        with no_predictions():
            self.assertEqual(read(self.stage.rescore(run))["actual"], 1)
