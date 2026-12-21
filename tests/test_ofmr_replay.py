"""V15–16。独立合成 Verify 登记，复评分不得用预测填补任何缺件。"""

from contextlib import ExitStack, contextmanager
from pathlib import Path
import unittest
from unittest.mock import patch

from tests import test_input_batches, test_ofmr_verify, test_pad_verify
from utils.experiment import ofmr_cli, ofmr_contract
from utils.experiment.inputs import (
    ofmr_input,
    ofmr_recovery as prepare_bones,
    rmfm_stage as prepare_features,
)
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
            (prepare_bones, ("prepare",)),
            (prepare_features, ("prepare",)),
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

    def seal(self, **request):
        cli = self.stage.f.cli
        source = self.stage.issue(self.stage.stage(**request))

        def prepare(option, path):
            return cli(
                ofmr_cli.inputs,
                option,
                path,
                "--binding",
                path.parents[1] / "private.json",
                "--output-root",
                self.directory,
            )

        ticket = prepare("--prepare-recovery", source)

        def run(method):
            return cli(
                ofmr_cli.predict,
                "--recover-ofmr",
                ticket,
                "--method",
                method,
                "--run-name",
                method,
            )

        a = run("M-A") if "3.1" in request.get("experiments", ["3.1"]) else None
        b = run("M-B")
        pair = None
        if "3.2" in request.get("experiments", ["3.2"]):
            t = prepare("--prepare-rmfm", b)
            pair = cli(ofmr_cli.predict, "--rmfm", t, "--run-name", "pair")
        return source, a, b, pair

    def score(self, flag, run, *options, blocked=None):
        with no_predictions():
            report = self.stage.f.cli(
                ofmr_cli.score,
                flag,
                run,
                *options,
                "--binding",
                run.parents[1] / "private.json",
                "--output-root",
                self.directory / "review",
                blocked=blocked,
            )
        result = read(report)
        self.assertEqual(result["ok"], blocked is None)
        if blocked is not None:
            self.assertFalse((report.parent / "verification.json").exists())
        return result

    def test_mask_provenance_in_all_feature_reviews(self):
        from utils.experiment.scoring import ofmr_windows

        _, _, b, pair = self.seal(experiments=["3.2"], conditions=["C14"])
        registered = ofmr_windows.registered

        @contextmanager
        def wrong_redraw(*args):
            # 仅模拟登记解包后拿到错误的抽取记录，保留遮挡位置及文件摘要。
            with registered(*args) as result:
                (mask,) = result[-1]["miss_id"].values()
                mask["retries"] += 1
                yield result

        for args in (
            ("--score-recovery", b, "--d13a"),
            ("--score-rmfm", pair),
            ("--score-rmfm", pair, "--d14"),
            ("--score-rmfm", pair, "--p6"),
        ):
            with (
                self.subTest(args=args),
                patch.object(ofmr_windows, "registered", wrong_redraw),
            ):
                self.score(*args, blocked="Invalid C14 attempts")
            self.assertEqual(self.score(*args)["actual"], 1)

    def test_wrong_draw_in_projected_mask(self):
        from utils.experiment.scoring import ofmr_windows

        source, a, b, _ = self.seal(experiments=["3.1"], conditions=["C6"])
        registered = ofmr_windows.registered

        @contextmanager
        def wrong_draw(*args):
            with registered(*args) as result:
                (row,) = result[2]
                result[-1]["miss_id"][row["miss_id"]]["draw"] = 2
                yield result

        for args in (
            ("--score-ofmr", source, "--d12"),
            ("--score-recovery", a, b, "--d11"),
        ):
            with (
                self.subTest(args=args),
                patch.object(ofmr_windows, "registered", wrong_draw),
            ):
                self.score(*args, blocked="draw")
            self.assertEqual(self.score(*args)["actual"], 1)

    def test_scoring_only_recovery_after_withdrawal(self):
        source, a, b, pair = self.seal()
        jobs = {
            "D11": (5, "--score-recovery", a, b, "--d11"),
            "D12": (3, "--score-ofmr", source, "--d12"),
            "D13a": (4, "--score-recovery", b, "--d13a"),
            "D13b": (4, "--score-rmfm", pair),
            "D14": (4, "--score-rmfm", pair, "--d14"),
            "ablation": (2, "--score-recovery", a, b, "--p6"),
            "p6": (4, "--score-rmfm", pair, "--p6"),
        }

        def replay(key):
            count, *args = jobs[key]
            doc = self.score(*args)
            self.assertEqual(
                (doc["actual"], doc["expected"], len(doc["members"])), (count,) * 3
            )
            self.assertIn(key, doc)
            # 同一封存与同一核验代码，剔除此次执行环境与计时字段。
            return {
                k: v
                for k, v in doc.items()
                if k not in ("time", "environment", "command")
            }

        original = {key: replay(key) for key in jobs}
        for ref, affected in (
            (a.parents[1] / "seals" / "M-A.ref", {"D11", "ablation"}),
            (Path(self.batch["batch"]["path"]).with_suffix(".ref"), set(jobs)),
        ):
            # 仅临时夹具内撤销，不能用上一次通过的分数替代当前登记。
            removed = ref.rename(ref.with_suffix(".withdrawn"))
            try:
                for key, (_, *args) in jobs.items():
                    with self.subTest(removed=ref, result=key):
                        if key in affected:
                            self.score(*args, blocked="No such file")
                        else:
                            self.assertEqual(replay(key), original[key])
            finally:
                removed.rename(ref)
        for f in (
            ofmr_contract.volleyball_graph,
            ofmr_contract.get_parameters,
            ofmr_contract._config,
        ):
            f.cache_clear()
        for key in reversed(jobs):
            self.assertEqual(replay(key), original[key])

    def test_complete_matrix_handoffs(self):
        """V16。单片段合成夹具，按条件和轮次核对跨表身份及下游索引。"""
        source, a, b, pair = self.seal(draws=[3, 1, 2])
        full = self.score("--score-ofmr", source)
        d11 = self.score("--score-recovery", b, a, "--d11")
        d12 = self.score("--score-ofmr", source, "--d12")
        d13a = self.score("--score-recovery", b, "--d13a")
        d13b = self.score("--score-rmfm", pair)
        d14 = self.score("--score-rmfm", pair, "--d14")
        skeleton = self.score("--score-recovery", a, b, "--p6")
        features = self.score("--score-rmfm", pair, "--p6")

        def inventory(report, conditions):
            wanted = {
                (c, d)
                for c in conditions
                for d in ((None,) if c == "C0" else (1, 2, 3))
            }
            rows = {(m["condition"], m["draw"]): m for m in report["members"]}
            self.assertEqual(rows.keys(), wanted)
            self.assertEqual(len(report["members"]), len(wanted))
            self.assertEqual(report["actual"], len(wanted))
            self.assertEqual(report["expected"], len(wanted))
            return rows

        gaps = inventory(d11, ["C1", "C2", "C5", "C6", "C7"])
        endpoints = inventory(d12, ["C5", "C6", "C7"])
        scope = ["C0", "C2", "C6", "C14"]
        remain = inventory(d13a, scope)
        streams = inventory(d13b, scope)
        errors = inventory(d14, scope)
        bones = inventory(skeleton, ["C5", "C6"])
        precision = inventory(features, scope)
        union = gaps | remain
        self.assertEqual((len(gaps.keys() & remain.keys()), len(union)), (6, 19))
        sealed = {m["token"]: m for m in full["members"]}
        self.assertEqual(len(sealed), 19)
        self.assertEqual({m["token"] for m in union.values()}, sealed.keys())
        for rows in (gaps, endpoints, remain, streams, errors, bones, precision):
            for key, row in rows.items():
                ref = union[key]
                for field in (
                    "token",
                    "source_id",
                    "input_id",
                    "truth_id",
                    "observable_id",
                    "seed",
                ):
                    self.assertEqual(row[field], ref[field], (key, field))
                if "methods" in row:
                    self.assertEqual(row["methods"]["M-B"], ref["methods"]["M-B"])
        for row in endpoints.values():
            self.assertEqual(row["result_id"], sealed[row["token"]]["result_id"])
        for key, row in bones.items():
            self.assertEqual(row["methods"], gaps[key]["methods"])
            self.assertEqual(row["p6"]["file"], row["token"] + ".npz")
        for key, row in precision.items():
            self.assertEqual(row["features"], streams[key]["features"])
            self.assertEqual(row["features"], errors[key]["features"])
            self.assertEqual("p6" in row, key[0] == "C14")
            if "p6" in row:
                self.assertEqual(row["p6"]["file"], row["token"] + ".npz")
        self.assertIsNone(remain["C0", None]["seed"])
        self.assertEqual(d13a["D13a"]["C0"]["ratio"]["draws"], [None])
        self.assertIsNone(d13a["D13a"]["C0"]["ratio"]["sd"])
        self.assertEqual(
            set(d14["D14"]["C14"]), set(d13b["D13b"]["C14"]) - {"J", "V", "B", "M"}
        )
        self.assertEqual(skeleton["model_input"], "not_run")
        self.assertEqual(features["p6"]["model_input"], "not_run")
        self.assertEqual(d13b["D13b"], d14["D13b"])
        self.assertEqual(d13b["table57"], features["table57"])
        self.assertEqual(len(d14["D14"]["C14"]), 8)
        case = d14["figure19b"]["selected"]
        self.assertIsNotNone(case)
        item = errors["C14", case["draw"]]
        self.assertEqual(case["token"], item["token"])
        self.assertEqual(case["components"], item["bias"]["candidate"]["components"])
