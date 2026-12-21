"""P3 Verify 分派。P1/P2 的旧命令及其封存指纹保持不变。"""

import argparse
from pathlib import Path
import sys

from . import pad_cli


def inputs():
    if "--prepare-sor-c7" in sys.argv[1:]:
        from .inputs.sor_extra import prepare

        p = argparse.ArgumentParser(
            description="准备 P3 合成补充观测", allow_abbrev=False
        )
        p.add_argument(
            "--prepare-sor-c7", action="store_true", default=argparse.SUPPRESS
        )
        p.add_argument("--experiment", type=Path, required=True)
        return pad_cli.dispatch(
            p, lambda experiment, prepare_sor_c7: prepare(experiment)
        )
    if "--prepare-sor" not in sys.argv[1:]:
        return pad_cli.inputs()
    from .inputs.sor_topk import prepare

    p = argparse.ArgumentParser(
        description="查询 P3 矩阵或复用完整 PAD", allow_abbrev=False
    )
    p.add_argument("--prepare-sor", action="store_true", required=True)
    p.add_argument("--experiment", type=Path, required=True)
    return pad_cli.dispatch(p, lambda experiment, prepare_sor: prepare(experiment))


def predict():
    if "--sor-c7" in {arg.split("=")[0] for arg in sys.argv[1:]}:
        from .predict.sor_extra import predict

        p = argparse.ArgumentParser(
            description="仅为补充观测封存 PAD-G", allow_abbrev=False
        )
        p.add_argument("--sor-c7", type=Path, required=True, dest="ticket")
        p.add_argument("--run-name", required=True, dest="name")
        return pad_cli.dispatch(p, predict)
    if "--sor" not in {arg.split("=")[0] for arg in sys.argv[1:]}:
        return pad_cli.predict()
    from .predict.sor import predict

    p = argparse.ArgumentParser(
        description="逐件核验匿名组并封存 P3 报警索引", allow_abbrev=False
    )
    p.add_argument("--sor", type=Path, required=True, dest="ticket")
    p.add_argument("--run-name", required=True, dest="name")
    if "--method" in {a.split("=")[0] for a in sys.argv[1:]}:
        from .predict import sor_stage, sor_blce, sor_gates

        p.add_argument(
            "--method",
            required=True,
            choices=(
                *sor_stage.METHODS,
                "BLCE",
                "sweep",
                "writeback",
                "topk",
                *sor_gates.METHODS,
            ),
        )

        p.add_argument("--block-size", type=int)
        p.add_argument("--reverse-members", action="store_true")

        def produce(ticket, name, method, block_size, reverse_members):
            if method == "topk":
                from .predict import sor_topk

                return sor_topk.predict(ticket, name, block_size, reverse_members)
            if block_size is not None or reverse_members:
                raise ValueError("Block order is only available for topk")
            if method == "writeback":
                from .predict import sor_writeback

                return sor_writeback.predict(ticket, name)
            if method == "sweep":
                from .predict import sor_sweep

                return sor_sweep.predict(ticket, name)
            if method in sor_gates.METHODS:
                return sor_gates.predict(ticket, name, method)
            return (sor_blce if method == "BLCE" else sor_stage).predict(
                ticket, name, method
            )

        return pad_cli.dispatch(p, produce)
    return pad_cli.dispatch(p, predict)


def score():
    if "--score-sor" not in {arg.split("=")[0] for arg in sys.argv[1:]}:
        return pad_cli.score()
    from .scoring.sor import score as check

    p = argparse.ArgumentParser(
        description="验封后独立核对 P3 报警与批次", allow_abbrev=False
    )
    p.add_argument("--score-sor", type=Path, required=True, dest="run")
    p.add_argument("--binding", type=Path, required=True, dest="private")
    p.add_argument("--output-root", type=Path, help="单独保存复评结果")
    p.add_argument(
        "--compare-score", type=Path, help="与已登记的 verification.json 比对"
    )
    p.add_argument("--score-sha256", help="旧版报告的外部登记摘要")

    def target(compare_score, score_sha256):
        if compare_score is None:
            if score_sha256 is not None:
                raise ValueError("Expected --compare-score")
            return None
        return compare_score, score_sha256

    if "--stage" in {a.split("=")[0] for a in sys.argv[1:]}:
        from .scoring import sor_stage

        p.add_argument(
            "--stage",
            choices=[
                "offsets",
                "blce",
                "ranking",
                "gate",
                "sweep",
                "writeback",
                "topk",
                "matched",
            ],
            required=True,
        )
        p.add_argument("--pair", type=Path, nargs="+", default=[])

        def evaluate(
            run, private, stage, pair, output_root, compare_score, score_sha256
        ):
            comparison = target(compare_score, score_sha256)
            if stage == "matched":
                from .scoring import sor_matched

                if pair:
                    raise ValueError("Both comparisons are bound by the topk ticket")
                return sor_matched.score(run, private, output_root, comparison)
            if stage == "topk":
                from .scoring import sor_topk

                if pair:
                    raise ValueError("B is bound by the topk ticket")
                return sor_topk.score(run, private, output_root, comparison)
            return sor_stage.score(run, private, stage, pair, output_root, comparison)

        return pad_cli.dispatch(p, evaluate)

    def index(run, private, output_root, compare_score, score_sha256):
        return check(run, private, output_root, target(compare_score, score_sha256))

    return pad_cli.dispatch(p, index)
