"""含球 MP-GCN 的工程核验公用配置。禁用历史运行的目录、权重与数据加载设置。"""

from pathlib import Path
import argparse
import platform
import sys
from uuid import uuid4

import numpy as np
import torch
import yaml

from utils.io import need, now, save, sha
from .pad_contract import ROOT, checked_bytes

CONFIG = ROOT / "atsr/resources/volleyball/effective_train_mps.yaml"
CONFIG_SHA = "4633277dfc5ffb25160268acb05ee3ec1fd00ee7f9efea52deba6d2c157fd1e3"


def config():
    cfg = yaml.safe_load(checked_bytes(CONFIG, CONFIG_SHA))
    return {
        k: cfg[k]
        for k in (
            "seed",
            "dataset",
            "model_type",
            "model_args",
            "optimizer",
            "optimizer_args",
            "lr_scheduler",
            "scheduler_args",
        )
    } | {
        "dataset_args": {
            k: v
            for k, v in cfg["dataset_args"].items()
            if k not in ("root_folder", "object_folder")
        }
    }


def version(*paths):
    files = ("uv.lock", "utils/experiment/mpgcn_verify.py", *paths)
    return dict(config=CONFIG_SHA, files={p: sha(ROOT / p) for p in files})


def dispatch(option, call, scope, *, flag=False, extra=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    if flag:
        parser.add_argument(option, action="store_true", dest="flag", required=True)
    else:
        parser.add_argument(option, type=Path, dest="source", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    if extra:
        extra(parser)
    args = vars(parser.parse_args())
    args.pop("flag", None)
    out = args.pop("output_root").resolve() / "mpgcn" / "Verify" / uuid4().hex
    out.mkdir(parents=True)
    context = dict(
        schema="atsr.mpgcn.verify.v1",
        entry=option,
        mode="Verify",
        formal=False,
        scope=scope,
        command=sys.argv[1:],
        time=now(),
        environment=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            torch=str(torch.__version__),
            numpy=np.__version__,
        ),
    )
    try:
        data = call(out=out, **args)
        need(not set(data).intersection(context), "Reserved fields")
        target = out / "verification.json"
        save(target, {**context, **data, "ok": True})
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        IndexError,
        TypeError,
        AssertionError,
    ) as exc:
        failure = out / "failure.json"
        save(
            failure,
            dict(
                **context,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                affected=option,
            ),
        )
        print(failure)
        parser.error(str(exc))
    print(target)
