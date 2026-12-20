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
        description="从已验收批次导出完整 PAD 的受限输入", allow_abbrev=False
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
        description="仅用公开票据运行并封存完整 PAD", allow_abbrev=False
    )
    p.add_argument("--pad", type=Path, required=True, dest="ticket")
    p.add_argument("--run-name", dest="name", required=True)
    dispatch(p, run)


def score():
    if not any(a.split("=")[0] == "--pad" for a in sys.argv[1:]):
        from .scoring.score import main

        return main()
    from .scoring.pad import score as run

    p = argparse.ArgumentParser(
        description="核对完整 PAD 封存并评分", allow_abbrev=False
    )
    p.add_argument("run", type=Path)
    p.add_argument("--pad", type=Path, required=True, dest="private")
    p.add_argument("--rescore", action="store_true")
    dispatch(p, run)
