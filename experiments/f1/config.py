"""The frozen Volleyball F1 protocol, perturbation settings and method matrix."""
import csv
from functools import lru_cache
from importlib.resources import files
import json

import numpy as np
import yaml

from evaluation.io import bits, need

PROTOCOL_DIR = files(__package__).joinpath("protocol")
RAW_METHODS = ("P0_Ref", "U", "Mask")
O0 = "wo_independent_reference"
ALL = "wo_selective_gate"
MA = "wo_missing_coordination"


def arms(matrix_row):
    return (matrix_row["primary_methods"] + "|" + matrix_row["c3_ablations"]).split("|")


@lru_cache(maxsize=1)
def protocol():
    config = yaml.safe_load(PROTOCOL_DIR.joinpath("protocol.yaml").read_text(encoding="utf-8"))
    with PROTOCOL_DIR.joinpath("matrix.csv").open(encoding="utf-8", newline="") as stream:
        matrix = {row["version"]: row for row in csv.DictReader(stream)}
    perturbations = json.loads(PROTOCOL_DIR.joinpath("perturbations.json").read_bytes())
    need(len(matrix) == 22 and sum(len(arms(row)) for row in matrix.values()) == 164, "冻结矩阵不完整")
    need(bits(np.asarray(perturbations["joint_weights"], dtype=np.float64)) ==
         perturbations["joint_weights_float64_sha256"], "扰动抽样权重与冻结值不符")
    return config, matrix, perturbations
