"""在加载识别器或 P0 生成入口之前，分派单独的 PAD Verify 请求。"""

import argparse
import sys
import zlib
from pathlib import Path
from zipfile import BadZipFile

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
    if "--prepare-calibration" in sys.argv[1:]:
        from .inputs.pad_training import prepare

        p = argparse.ArgumentParser(
            description="从已核验训练人体准备无扰动标定输入", allow_abbrev=False
        )
        p.add_argument(
            "--prepare-calibration", action="store_true", default=argparse.SUPPRESS
        )
        p.add_argument("--experiment", type=Path, required=True)
        return dispatch(p, lambda experiment, prepare_calibration: prepare(experiment))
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
    keys = {a.split("=")[0] for a in sys.argv[1:]}
    if "--derive-pad" in keys:
        from .predict.pad_decisions import RULES, derive

        p = argparse.ArgumentParser(
            description="用完整 PAD 封存独立登记派生判定", allow_abbrev=False
        )
        p.add_argument("--derive-pad", required=True, type=Path, dest="run")
        p.add_argument("--rule", choices=RULES, required=True)
        p.add_argument("--run-name", dest="name", required=True)
        p.add_argument("--calibration-run", type=Path)
        return dispatch(p, derive)
    if keys.intersection({"--calibrate-pad", "--verify-calibration"}):
        from .predict import pad_component_fit
        from .predict.pad_components import COMPONENTS
        from .predict.pad_training import process

        p = argparse.ArgumentParser(
            description="完整 PAD 训练标定，或复用已核验参数", allow_abbrev=False
        )
        choice = p.add_mutually_exclusive_group(required=True)
        choice.add_argument("--calibrate-pad", type=Path)
        choice.add_argument("--verify-calibration", type=Path)
        p.add_argument("--run-name")
        p.add_argument("--strategy", choices=("G", "J", *COMPONENTS))
        p.add_argument("--component", action="append", choices=COMPONENTS)

        def calibration(
            calibrate_pad, verify_calibration, run_name, strategy, component
        ):
            if component is not None:
                if calibrate_pad is None or strategy is not None:
                    p.error("--component requires --calibrate-pad without --strategy")
                return pad_component_fit.fit(calibrate_pad, run_name, component)
            if strategy in COMPONENTS:
                if verify_calibration is None or run_name is not None:
                    p.error("Expected --verify-calibration")
                return pad_component_fit.reuse(verify_calibration, strategy)
            return process(calibrate_pad, verify_calibration, run_name, strategy)

        return dispatch(p, calibration)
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
    if "--score-pad-offsets" in sys.argv[1:]:
        from .scoring.pad_offsets import parser, score as offsets

        return dispatch(parser(), offsets)

    if "--score-pad-decisions" in sys.argv[1:]:
        from .scoring.pad_decisions import score as compare_decisions

        p = argparse.ArgumentParser(
            description="先核验判定封存，再关联评分真值", allow_abbrev=False
        )
        p.add_argument(
            "--score-pad-decisions", type=Path, nargs="+", dest="runs", required=True
        )
        p.add_argument("--pad", type=Path, required=True, dest="private")
        p.add_argument("--rescore", action="store_true")
        p.add_argument("--group-run", type=Path)
        p.add_argument("--transfer", action="store_true")
        return dispatch(p, compare_decisions)
    if "--score-calibration" in {a.split("=")[0] for a in sys.argv[1:]}:
        from .scoring.pad_training import score as training

        p = argparse.ArgumentParser(
            description="从训练标定封存复核 C0", allow_abbrev=False
        )
        p.add_argument("--score-calibration", type=Path, required=True, dest="run")
        p.add_argument("--rescore", action="store_true")
        return dispatch(p, training)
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
