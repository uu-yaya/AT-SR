"""三个入口沿用原有分派，旧 PAD 和 SOR 的指纹保持不变。"""

import argparse
from pathlib import Path
import sys

from . import sor_cli, pad_cli


def inputs():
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


def predict():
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
    if "--score-ofmr" not in {arg.split("=")[0] for arg in sys.argv[1:]}:
        return sor_cli.score()
    from .scoring.ofmr_upstream import score as check

    parser = argparse.ArgumentParser(
        description="复核 P4 登记和已封存的上游写回", allow_abbrev=False
    )
    parser.add_argument("--score-ofmr", type=Path, required=True, dest="run")
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    return pad_cli.dispatch(parser, check)
