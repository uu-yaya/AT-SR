"""在加载识别器或 P0 生成入口之前，分派单独的 PAD Verify 请求。"""

import argparse
from pathlib import Path
import sys
from zipfile import BadZipFile
import zlib

import yaml


def dispatch(parser, call):
    args = parser.parse_args()
    try:
        print(call(**vars(args)))
    except (
        OSError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        yaml.YAMLError,
        EOFError,
        BadZipFile,
        zlib.error,
    ) as exc:
        parser.error(f"PAD Verify: {exc}")


def inputs():
    if "--prepare-pad" not in sys.argv[1:]:
        from .inputs.build import main

        return main()
    from .inputs.pad import prepare

    p = argparse.ArgumentParser(
        description="从已验收批次导出两种 PAD 方案共用的受限输入", allow_abbrev=False
    )
    p.add_argument("--prepare-pad", action="store_true", default=argparse.SUPPRESS)
    p.add_argument("--experiment", type=Path, required=True)
    dispatch(p, lambda experiment, prepare_pad: prepare(experiment))


def predict():
    if not any(a.split("=")[0] == "--pad" for a in sys.argv[1:]):
        from atsr.recognition import main

        return main()
    from .predict.pad import predict as run

    p = argparse.ArgumentParser(
        description="仅用公开票据运行并封存一种 PAD 方案", allow_abbrev=False
    )
    p.add_argument("--pad", type=Path, required=True, dest="ticket")
    p.add_argument("--run-name", dest="name", required=True)
    p.add_argument(
        "--pad-scheme",
        choices=("A", "B"),
        default="B",
        dest="scheme",
        help="A 为 PAD w/o MCTI，B 为完整 PAD（默认）",
    )
    dispatch(p, run)


def score():
    if not any(a.split("=")[0] == "--pad" for a in sys.argv[1:]):
        from .scoring.score import main

        return main()
    from .scoring.pad import score as run
    from .scoring.pad_reports import REPORTS

    p = argparse.ArgumentParser(
        description="核对 PAD 封存并评分或执行 A、B 逐点核验", allow_abbrev=False
    )
    p.add_argument("run", type=Path)
    p.add_argument("--pad", type=Path, required=True, dest="private")
    p.add_argument("--rescore", action="store_true")
    p.add_argument(
        "--pair-with", type=Path, help="以 A 为 run，指定已封存的 B 运行目录"
    )
    p.add_argument(
        "--pad-report",
        action="append",
        choices=sorted(REPORTS),
        dest="reports",
        help="验封后导出指定配对报告，可重复选择不同报告",
    )
    p.add_argument(
        "--display-digits",
        type=int,
        choices=range(10),
        help="仅调整配对报告展示副本的小数位数",
    )
    dispatch(p, run)
