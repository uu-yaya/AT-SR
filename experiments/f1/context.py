"""Paths of a single evaluation process, selected by the public command-line entry."""
from functools import cache
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from atsr.access import install_blind_guard
from evaluation.io import bits, mapped, need, new_array, now, observed, read, save, sha, table, verify_files
from .config import RAW_METHODS, arms as registered_arms, protocol

RUN = Path(os.environ["ATSR_EVAL_RUN"]).resolve()
OUTPUT = Path(os.environ.get("ATSR_SCORE_OUTPUT", RUN)).resolve()
INPUT, TRUTH, COORD, PRED, RECEIPT = [RUN / n for n in ("inputs", "evaluation_only", "coordinates", "predictions", "receipts")]
SCORE, SCORE_RECEIPTS = OUTPUT / "scores", OUTPUT / "receipts"
CFG, MATRIX, _ = protocol()
N = int(read(RECEIPT / "inputs_frozen.json")["n"])
XY_SHAPE = (N, 20, 12, 17, 2)
STATE_SHAPE = XY_SHAPE[:-1]


def arms(version):
    return registered_arms(MATRIX[version])


def raw(version):
    return mapped(INPUT / (version + ".npy"))


def video_ids():
    return sorted({int(n.split("-")[0]) for n in read(INPUT / "roster.json")})


@cache
def bound(stage):
    if stage == "score":
        path = PRED / "predictions_frozen.json"
        need(path.is_file() and sha(path) == (PRED / "predictions_frozen.sha256").read_text().split()[0],
             "必须先冻结全部预测并核对 SHA-256")
        return
    need(not (PRED / "predictions_frozen.json").exists(), "该次预测已经封存")
    install_blind_guard(TRUTH, SCORE)
