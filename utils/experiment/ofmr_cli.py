"""三个入口沿用原有分派，旧 PAD 和 SOR 的指纹保持不变。"""

import argparse
from pathlib import Path
import sys

from . import sor_cli, pad_cli, preflight


def inputs():
    if preflight.dispatch("inputs"):
        return
    if "--prepare-comparison" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .inputs.recognition_comparison import prepare as compare_methods
        from .mpgcn_verify import dispatch

        def method_args(parser):
            parser.add_argument("--admission-sha256", required=True)
            parser.add_argument("--identity", type=Path, required=True)
            parser.add_argument("--identity-sha256", required=True)
            parser.add_argument("--request", action="append", required=True)
            parser.add_argument("--variant", choices=("base", "labels"), default="base")

        return dispatch(
            "--prepare-comparison", compare_methods, "synthetic", extra=method_args
        )

    if "--prepare-59a" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .inputs.recognition_cases import prepare as comparison
        from .mpgcn_verify import dispatch

        def comparison_args(parser):
            parser.add_argument("--admission-sha256", required=True)
            parser.add_argument("--identity", type=Path, required=True)
            parser.add_argument("--identity-sha256", required=True)
            parser.add_argument("--condition", action="append")
            parser.add_argument("--fixture-weights", type=Path)
            parser.add_argument("--variant", choices=("base", "labels"), default="base")

        return dispatch("--prepare-59a", comparison, "synthetic", extra=comparison_args)

    if "--prepare-recognition" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .inputs.recognition_windows import prepare as windows
        from .mpgcn_verify import dispatch

        def window_args(parser):
            parser.add_argument("--admission-sha256", required=True)
            parser.add_argument("--identity", type=Path, required=True)
            parser.add_argument("--identity-sha256", required=True)
            parser.add_argument(
                "--method", choices=("Clean-Ref", "Unrepaired"), required=True
            )
            parser.add_argument(
                "--variant", choices=("base", "labels", "truth"), default="base"
            )

        return dispatch(
            "--prepare-recognition", windows, "synthetic", extra=window_args
        )

    if "--recognition-lineage" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .inputs.recognition_lineage import register
        from .mpgcn_verify import dispatch

        def registered(parser):
            parser.add_argument("--series-sha256", required=True)

        return dispatch(
            "--recognition-lineage", register, "synthetic", extra=registered
        )

    if "--recognition-plan" in sys.argv[1:]:
        from .inputs.recognition_plan import prepare as plan
        from .mpgcn_verify import dispatch

        def query(parser):
            parser.add_argument("--request", action="append")
            parser.add_argument("--previous", type=Path)
            parser.add_argument("--previous-sha256")

        return dispatch("--recognition-plan", plan, "synthetic", flag=True, extra=query)

    if "--mpgcn-fixed" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .inputs.mpgcn_fixed import prepare as fixed_inputs
        from .mpgcn_verify import dispatch

        def paths(parser):
            origin = parser.add_mutually_exclusive_group(required=True)
            origin.add_argument("--raw-root", type=Path)
            origin.add_argument("--snapshots", type=Path)

        return dispatch("--mpgcn-fixed", fixed_inputs, "registered-fixed", extra=paths)

    if "--mpgcn-synthetic" in sys.argv[1:]:
        from .inputs.mpgcn_validation import prepare as make_synthetic
        from .mpgcn_verify import dispatch

        return dispatch("--mpgcn-synthetic", make_synthetic, "synthetic", flag=True)

    if "--mpgcn-roster" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .inputs.mpgcn_roster import verify
        from .mpgcn_verify import dispatch

        return dispatch("--mpgcn-roster", verify, "registered-metadata")

    if "--prepare-rmfm" in {arg.split("=")[0] for arg in sys.argv[1:]}:
        from .inputs.rmfm_stage import prepare as features

        parser = argparse.ArgumentParser(
            description="P4 剩余缺失特征屏蔽", allow_abbrev=False
        )
        parser.add_argument("--prepare-rmfm", type=Path, required=True, dest="run")
        parser.add_argument("--binding", type=Path, required=True)
        parser.add_argument("--output-root", type=Path, required=True)
        return pad_cli.dispatch(parser, features)

    if "--prepare-recovery" in {arg.split("=")[0] for arg in sys.argv[1:]}:
        from .inputs.ofmr_recovery import prepare as recovery

        parser = argparse.ArgumentParser(description="P4 缺失恢复", allow_abbrev=False)
        parser.add_argument("--prepare-recovery", type=Path, required=True, dest="run")
        parser.add_argument("--binding", type=Path, required=True)
        parser.add_argument("--output-root", type=Path, required=True)
        return pad_cli.dispatch(parser, recovery)

    if "--prepare-ofmr" not in sys.argv[1:]:
        return sor_cli.inputs()
    from .inputs.ofmr_input import prepare

    parser = argparse.ArgumentParser(
        description="查询 P4 计划或准备匿名窗口", allow_abbrev=False
    )
    parser.add_argument("--prepare-ofmr", action="store_true", required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    return pad_cli.dispatch(
        parser, lambda experiment, prepare_ofmr: prepare(experiment)
    )


def _round(parser):
    parser.add_argument("--model", choices=("A", "B"), required=True)
    parser.add_argument("--epoch", type=int, required=True)


def _checkpoint(parser):
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--receipt-sha256", required=True)


def predict():
    if preflight.dispatch("predict"):
        return
    if "--predict-comparison" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .predict.recognition_comparison import predict as compare_methods
        from .mpgcn_verify import dispatch

        def method_args(parser):
            parser.add_argument("--grant-sha256", required=True)
            parser.add_argument("--previous", type=Path)
            parser.add_argument("--previous-sha256")

        return dispatch(
            "--predict-comparison", compare_methods, "synthetic", extra=method_args
        )

    if "--predict-59a" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .predict.recognition_table import predict as comparison
        from .mpgcn_verify import dispatch

        def comparison_args(parser):
            parser.add_argument("--grant-sha256", required=True)
            parser.add_argument("--previous", type=Path)
            parser.add_argument("--previous-sha256")

        return dispatch("--predict-59a", comparison, "synthetic", extra=comparison_args)

    if "--blind-recognition" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .predict.recognition_blind import predict as run_blind
        from .mpgcn_verify import dispatch

        def blind_args(parser):
            parser.add_argument("--grant-sha256", required=True)

        return dispatch("--blind-recognition", run_blind, "synthetic", extra=blind_args)

    if "--recognition-model" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .predict.recognition_model import verify as model_check
        from .mpgcn_verify import dispatch

        def credentials(parser):
            parser.add_argument("--identity-sha256", required=True)
            parser.add_argument("--require-formal", action="store_true")

        return dispatch(
            "--recognition-model", model_check, "synthetic", extra=credentials
        )

    if "--recognition-probe" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .predict.recognition_probe import run as simulate
        from .mpgcn_verify import dispatch

        def actions(parser):
            parser.add_argument("--plan-sha256", required=True)
            action = parser.add_mutually_exclusive_group()
            action.add_argument("--recheck", action="store_true")
            action.add_argument("--rebuild", action="store_true")

        return dispatch("--recognition-probe", simulate, "synthetic", extra=actions)

    if "--check-mpgcn-frozen" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .predict.mpgcn_frozen import verify as frozen_verify
        from .mpgcn_verify import dispatch

        def frozen_args(parser):
            parser.add_argument("--identity-sha256", required=True)
            parser.add_argument("--require-formal", action="store_true")

        return dispatch(
            "--check-mpgcn-frozen", frozen_verify, "synthetic", extra=frozen_args
        )

    if "--mpgcn-recovery" in sys.argv[1:]:
        from .mpgcn_recovery import verify as recovery_demo
        from .mpgcn_verify import dispatch

        return dispatch("--mpgcn-recovery", recovery_demo, "synthetic", flag=True)

    if "--mpgcn-validate-fixed" in {v.split("=")[0] for v in sys.argv[1:]}:
        from . import mpgcn_fixed_validation as fixed
        from .mpgcn_verify import dispatch

        return dispatch(fixed.ENTRY, fixed.verify, fixed.SCOPE, extra=_checkpoint)

    if "--mpgcn-two-steps" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .predict.mpgcn_updates import verify as update
        from .mpgcn_verify import dispatch

        def training(parser):
            parser.add_argument("--p0", type=Path, required=True)
            parser.add_argument("--annotations", type=Path, required=True)

        return dispatch("--mpgcn-two-steps", update, "registered-train", extra=training)

    if "--mpgcn-series" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .predict.mpgcn_series import issue as series_issue
        from .mpgcn_verify import dispatch

        def scenario(parser):
            parser.add_argument(
                "--scenario", choices=("tie", "zero", "first50"), required=True
            )

        return dispatch("--mpgcn-series", series_issue, "synthetic", extra=scenario)

    if "--mpgcn-reload" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .predict.mpgcn_series import reload as series_reload
        from .mpgcn_verify import dispatch

        def replay(parser):
            parser.add_argument("--series-sha256", required=True)
            parser.add_argument("--epoch", type=int, required=True)

        return dispatch("--mpgcn-reload", series_reload, "synthetic", extra=replay)

    if "--mpgcn-batch" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .predict.mpgcn_batch import verify as fixed_batch
        from .mpgcn_verify import dispatch

        def partition(parser):
            parser.add_argument(
                "--split", choices=("train", "validation"), required=True
            )

        return dispatch(
            "--mpgcn-batch", fixed_batch, "registered-fixed", extra=partition
        )

    if "--mpgcn-validation" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .predict.mpgcn_validation import predict as validate
        from .mpgcn_verify import dispatch

        return dispatch("--mpgcn-validation", validate, "synthetic", extra=_round)

    if "--mpgcn-tail" in sys.argv[1:]:
        from .predict.mpgcn_validation import author_tail
        from .mpgcn_verify import dispatch

        return dispatch("--mpgcn-tail", author_tail, "synthetic", flag=True)

    if "--mpgcn-schedule" in sys.argv[1:]:
        from .predict.mpgcn_schedule import verify
        from .mpgcn_verify import dispatch

        return dispatch("--mpgcn-schedule", verify, "optimizer-only", flag=True)

    if "--mpgcn-direct" in sys.argv[1:]:
        from .predict.mpgcn_direct import verify
        from .mpgcn_verify import dispatch

        return dispatch("--mpgcn-direct", verify, "synthetic", flag=True)

    if "--rmfm" in {arg.split("=")[0] for arg in sys.argv[1:]}:
        from .predict.rmfm_stage import predict as features

        parser = argparse.ArgumentParser(
            description="P4 剩余缺失特征屏蔽", allow_abbrev=False
        )
        parser.add_argument("--rmfm", type=Path, required=True, dest="ticket")
        parser.add_argument("--run-name", required=True, dest="name")
        return pad_cli.dispatch(parser, features)

    if "--recover-ofmr" in {arg.split("=")[0] for arg in sys.argv[1:]}:
        from .predict.ofmr_recovery import predict as recovery

        parser = argparse.ArgumentParser(description="P4 缺失恢复", allow_abbrev=False)
        parser.add_argument("--recover-ofmr", type=Path, required=True, dest="ticket")
        parser.add_argument("--method", choices=["M-A", "M-B"], required=True)
        parser.add_argument("--run-name", required=True, dest="name")
        return pad_cli.dispatch(parser, recovery)

    if "--ofmr" not in {arg.split("=")[0] for arg in sys.argv[1:]}:
        return sor_cli.predict()
    from .predict.ofmr_upstream import predict as run

    parser = argparse.ArgumentParser(
        description="P4 上游完整 PAD-G 和 SOR", allow_abbrev=False
    )
    parser.add_argument("--ofmr", type=Path, required=True, dest="ticket")
    parser.add_argument("--run-name", required=True, dest="name")
    return pad_cli.dispatch(parser, run)


def score():
    if preflight.dispatch("score"):
        return
    methods = {v.split("=")[0] for v in sys.argv[1:]}
    if "--verify-presentation-package" in methods:
        from .presentation_package import main as package

        return package(sys.argv[1:])
    if "--verify-presentation" in methods:
        for i, arg in enumerate(sys.argv[1:], 1):
            if arg == "--verify-presentation=replay" or (
                arg == "--verify-presentation" and sys.argv[i + 1:i + 2] == ["replay"]
            ):
                from .presentation_replay import main as replay

                return replay(sys.argv[1:])
        from .presentation import dispatch

        return dispatch()

    if (
        "--verify-recognition-chain" in methods
        or "--score-recognition-matrix" in methods
    ):
        from .mpgcn_verify import dispatch
        from .scoring import recognition_chain

        def chain_args(parser):
            parser.add_argument("--receipt-sha256", required=True)
            parser.add_argument("--ancestor", type=Path, action="append")
            parser.add_argument("--ancestor-sha256", action="append")

        if "--verify-recognition-chain" in methods:
            return dispatch(
                "--verify-recognition-chain",
                recognition_chain.verify,
                "synthetic",
                extra=chain_args,
            )

        from .scoring import recognition_matrix

        def matrix_args(parser):
            chain_args(parser)
            parser.add_argument("--binding", type=Path, required=True)
            parser.add_argument("--replay-receipt", type=Path)
            parser.add_argument("--replay-sha256")

        return dispatch(
            "--score-recognition-matrix",
            recognition_matrix.score,
            "synthetic",
            extra=matrix_args,
        )
    if "--verify-presentation-timing" in methods:
        from .scoring.presentation_timing import main as timing

        return timing()
    if methods & {
        "--score-comparison",
        "--score-association",
        "--score-62",
        "--score-comparison-intervals",
    }:
        from .scoring.recognition_comparison import score as compare_methods
        from .mpgcn_verify import dispatch

        def method_args(parser):
            parser.add_argument("--seal-sha256", required=True)
            parser.add_argument("--grant-sha256", required=True)
            parser.add_argument("--binding", type=Path, required=True)

            parser.add_argument("--replay-receipt", type=Path)
            parser.add_argument("--replay-sha256")

            if "--score-62" in methods:
                parser.add_argument("--row", action="append")

            if "--score-comparison-intervals" in methods:
                parser.add_argument("--compare-intervals", type=Path)
                parser.add_argument("--intervals-sha256")

        if "--score-comparison-intervals" in methods:
            from .scoring.recognition_comparison_intervals import (
                score as comparison_intervals,
            )

            return dispatch(
                "--score-comparison-intervals",
                comparison_intervals,
                "synthetic",
                extra=method_args,
            )
        if "--score-62" in methods:
            from .scoring.recognition_62 import score as table62

            return dispatch("--score-62", table62, "synthetic", extra=method_args)
        if "--score-association" in methods:
            from .scoring.recognition_association import score as association

            return dispatch(
                "--score-association", association, "synthetic", extra=method_args
            )
        return dispatch(
            "--score-comparison", compare_methods, "synthetic", extra=method_args
        )

    requested = {v.split("=")[0] for v in sys.argv[1:]}
    if requested & {"--score-states", "--score-59a", "--score-59b"}:
        from .scoring.recognition_59a import score as comparison
        from .mpgcn_verify import dispatch

        def comparison_args(parser):
            parser.add_argument("--grant-sha256", required=True)
            parser.add_argument("--seal-sha256", required=True)
            parser.add_argument("--binding", type=Path, required=True)

            if "--score-59b" in requested:
                parser.add_argument("--row", action="append")

        if "--score-59b" in requested:
            from .scoring.recognition_59b import score as table_b

            return dispatch("--score-59b", table_b, "synthetic", extra=comparison_args)

        if "--score-states" in requested:
            from .scoring.recognition_states import score as states

            return dispatch(
                "--score-states", states, "synthetic", extra=comparison_args
            )
        return dispatch("--score-59a", comparison, "synthetic", extra=comparison_args)

    flags = {v.split("=")[0] for v in sys.argv[1:]}
    if "--score-recognition" in flags:
        from .scoring.recognition_scores import score as replay
        from .mpgcn_verify import dispatch

        def evaluation_args(parser):
            parser.add_argument("--seal-sha256", required=True)
            parser.add_argument("--grant-sha256", required=True)
            parser.add_argument("--binding", type=Path, required=True)

        return dispatch(
            "--score-recognition", replay, "synthetic", extra=evaluation_args
        )

    if "--recognition-intervals" in flags:
        from .scoring.recognition_intervals import score as intervals
        from .mpgcn_verify import dispatch

        def ledger_pin(parser):
            parser.add_argument("--index-sha256", required=True)

        return dispatch(
            "--recognition-intervals", intervals, "synthetic", extra=ledger_pin
        )

    if "--admit-recognition" in flags:
        from .scoring.recognition_admission import admit
        from .mpgcn_verify import dispatch

        def evidence(parser):
            for item in ("series", "ledger", "binding", "review", "lineage"):
                parser.add_argument("--" + item, type=Path, required=True)
            for pin in ("lineage", "freeze", "identity"):
                parser.add_argument("--" + pin + "-sha256", required=True)
            parser.add_argument("--require-formal", action="store_true")

        return dispatch("--admit-recognition", admit, "synthetic", extra=evidence)

    if "--freeze-mpgcn" in flags:
        from .scoring.mpgcn_freeze import freeze
        from .mpgcn_verify import dispatch

        def freeze_args(parser):
            parser.add_argument("--review-sha256", required=True)
            parser.add_argument("--series", type=Path, required=True)
            parser.add_argument("--series-sha256", required=True)
            parser.add_argument("--ledger", type=Path, required=True)
            parser.add_argument("--ledger-sha256", required=True)
            parser.add_argument("--binding", type=Path, required=True)

        return dispatch("--freeze-mpgcn", freeze, "synthetic", extra=freeze_args)

    if "--check-mpgcn-recovery" in flags:
        from .mpgcn_recovery import review as recovery_check
        from .mpgcn_verify import dispatch

        def recovery_args(parser):
            parser.add_argument("--receipt-sha256", required=True)

        return dispatch(
            "--check-mpgcn-recovery", recovery_check, "synthetic", extra=recovery_args
        )

    if "--score-mpgcn-fixed" in flags:
        from .scoring.mpgcn_fixed_validation import verify as fixed_score
        from .mpgcn_verify import dispatch

        def fixed_args(parser):
            _checkpoint(parser)
            parser.add_argument("--seal-sha256", required=True)
            parser.add_argument("--p0", type=Path, required=True)
            labels = parser.add_mutually_exclusive_group(required=True)
            labels.add_argument("--annotations", type=Path)
            labels.add_argument("--binding", type=Path)
            parser.add_argument("--binding-sha256")

        return dispatch(
            "--score-mpgcn-fixed",
            fixed_score,
            "registered-validation",
            extra=fixed_args,
        )

    if "--check-mpgcn-updates" in flags:
        from .scoring.mpgcn_updates import verify as review
        from .mpgcn_verify import dispatch

        def updates(parser):
            parser.add_argument("--receipt-sha256", required=True)
            parser.add_argument("--p0", type=Path, required=True)

        return dispatch(
            "--check-mpgcn-updates", review, "registered-train", extra=updates
        )

    if flags.intersection({"--score-mpgcn-series", "--review-mpgcn"}):
        from .scoring import mpgcn_series
        from .mpgcn_verify import dispatch

        def series_args(parser):
            parser.add_argument("--series-sha256", required=True)
            parser.add_argument("--binding", type=Path, required=True)
            if "--review-mpgcn" in flags:
                parser.add_argument("--ledger-sha256", required=True)
                parser.add_argument("--series", type=Path, required=True)

        if "--review-mpgcn" in flags:
            return dispatch(
                "--review-mpgcn", mpgcn_series.review, "synthetic", extra=series_args
            )
        return dispatch(
            "--score-mpgcn-series", mpgcn_series.score, "synthetic", extra=series_args
        )

    if "--score-mpgcn" in {v.split("=")[0] for v in sys.argv[1:]}:
        from .scoring.mpgcn_validation import score as validate
        from .mpgcn_verify import dispatch

        def sealed(parser):
            _round(parser)
            parser.add_argument("--seal-sha256", required=True)
            parser.add_argument("--binding", type=Path, required=True)

        return dispatch("--score-mpgcn", validate, "synthetic", extra=sealed)

    if "--score-rmfm" in {arg.split("=")[0] for arg in sys.argv[1:]}:
        from .scoring.rmfm_stage import score as features

        parser = argparse.ArgumentParser(
            description="P4 剩余缺失特征屏蔽", allow_abbrev=False
        )
        parser.add_argument("--score-rmfm", type=Path, required=True, dest="run")
        parser.add_argument("--binding", type=Path, required=True)
        parser.add_argument("--output-root", type=Path, required=False)
        table = parser.add_mutually_exclusive_group()
        table.add_argument("--d14", action="store_true")
        table.add_argument("--p6", action="store_true")

        def feature_review(d14, p6, **kwargs):
            if p6:
                from .scoring import rmfm_handoff

                return features(**kwargs, report=rmfm_handoff)
            if d14:
                from .scoring import rmfm_bias

                return features(**kwargs, report=rmfm_bias)
            return features(**kwargs)

        return pad_cli.dispatch(parser, feature_review)

    if "--check-recovery-c14" in {arg.split("=")[0] for arg in sys.argv[1:]}:
        from .scoring.ofmr_c14 import score as validation

        parser = argparse.ArgumentParser(
            description="验证集 C14 专项回查", allow_abbrev=False
        )
        parser.add_argument(
            "--check-recovery-c14", type=Path, required=True, dest="ref"
        )
        parser.add_argument("--output-root", type=Path, required=True)
        return pad_cli.dispatch(parser, validation)

    if "--score-recovery" in {arg.split("=")[0] for arg in sys.argv[1:]}:

        def recovery(d11, d13a, p6, **kwargs):
            if p6:
                from .scoring.ofmr_handoff import score as review
            elif d11:
                from .scoring.ofmr_fill import score as review
            elif d13a:
                from .scoring.ofmr_remaining import score as review
            else:
                from .scoring.ofmr_recovery import score as review
            return review(**kwargs)

        parser = argparse.ArgumentParser(description="P4 缺失恢复", allow_abbrev=False)
        parser.add_argument(
            "--score-recovery", type=Path, nargs="+", required=True, dest="runs"
        )
        parser.add_argument("--binding", type=Path, required=True)
        parser.add_argument("--output-root", type=Path)
        table = parser.add_mutually_exclusive_group()
        table.add_argument("--d11", action="store_true")
        table.add_argument("--d13a", action="store_true")
        table.add_argument("--p6", action="store_true")
        return pad_cli.dispatch(parser, recovery)

    if "--score-ofmr" not in {arg.split("=")[0] for arg in sys.argv[1:]}:
        return sor_cli.score()

    def check(d12, **kwargs):
        if d12:
            from .scoring.ofmr_endpoints import score as review
        else:
            from .scoring.ofmr_upstream import score as review
        return review(**kwargs)

    parser = argparse.ArgumentParser(
        description="复核 P4 登记和已封存的上游写回", allow_abbrev=False
    )
    parser.add_argument("--d12", action="store_true", help="从上游独立复核人工偏移端点")
    parser.add_argument("--score-ofmr", type=Path, required=True, dest="run")
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    return pad_cli.dispatch(parser, check)
