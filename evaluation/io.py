"""Portable storage layout and the registered Volleyball protocol."""
import csv
from datetime import datetime
from functools import lru_cache
import gzip
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
import yaml

RAW_METHODS = ("P0_Ref", "U", "Mask")
O0 = "wo_independent_reference"
ALL = "wo_selective_gate"
MA = "wo_missing_coordination"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bits(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        try:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            os.unlink(stream.name)
            raise
    os.replace(stream.name, path)


def mapped(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def new_array(path, shape, dtype):
    return np.lib.format.open_memmap(path, "w+", dtype=dtype, shape=shape)


def observed(xy):
    return np.isfinite(xy).all(axis=-1) & np.any(xy != 0, axis=-1)


def table(path, rows):
    open_text = gzip.open if str(path).endswith(".gz") else open
    with open_text(path, "wt", encoding="utf-8", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


@lru_cache(maxsize=1)
def protocol():
    location = files("evaluation").joinpath("protocols", "volleyball", "group")
    config = yaml.safe_load(location.joinpath("protocol.yaml").read_text())
    with location.joinpath("matrix.csv").open() as stream:
        matrix = {row["version"]: row for row in csv.DictReader(stream)}
    perturbations = json.loads(location.joinpath("perturbations.json").read_bytes())
    need(len(matrix) == 22 and sum(len(arms(row)) for row in matrix.values()) == 164, "冻结矩阵不完整")
    need(bits(np.asarray(perturbations["joint_weights"], dtype=np.float64)) ==
         perturbations["joint_weights_float64_sha256"], "扰动抽样权重与冻结值不符")
    return config, matrix, perturbations


def arms(matrix_row):
    return (matrix_row["primary_methods"] + "|" + matrix_row["c3_ablations"]).split("|")


def verify_files(root, hashes):
    for name, expected in hashes.items():
        path = Path(root) / name
        need(path.resolve().is_relative_to(Path(root).resolve()) and sha(path) == expected,
             f"文件指纹不符 {path}")
