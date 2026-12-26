"""从封存的 WS-41 训练分数核对同档全局与逐关节报警，输出 CSV 到标准输出。"""

import argparse
import csv
import sys

import numpy as np

from utils.io import need, read, sha, verify_files
from utils.readers.anatomy import COCO
from ws_trace import location, rows, plan


def audit(run):
    src = location(run)
    out = location(run, "results")
    proof = read(out / "receipt.json")
    need(
        proof["run"] == run
        and proof["plan"] == plan()
        and sha(src / "trace.json") == proof["trace_sha256"],
        "Wrong training batch",
    )
    verify_files(out, proof["outputs"])
    verify_files(src, read(src / "trace.json")["indices"])
    data = read(out / "candidates.json")
    need(
        data["coco_order"] == list(COCO) and data["training_only"],
        "Expected WS-41 COCO training",
    )
    levels = plan()["J"]
    common = np.zeros((len(levels), 17), np.int64)
    global_hits = np.zeros_like(common)
    joint_hits = np.zeros_like(common)
    for v in rows(src / "videos.csv"):
        path = src / (v["video"] + ".npz")
        need(sha(path) == v["sha256"], "Wrong trace")
        with np.load(path, allow_pickle=False) as z:
            score, mask = z["score"], z["peak"] & z["can"]
        for i, k in enumerate(levels):
            g = mask & (score > data["global_thresholds"][str(k)])
            j = mask & (score > np.array(data["joint_thresholds"][str(k)]))
            global_hits[i] += g.sum(axis=(0, 1, 2))
            joint_hits[i] += j.sum(axis=(0, 1, 2))
            common[i] += (g & j).sum(axis=(0, 1, 2))
    expected_g = rows(out / "global_by_joint.csv")
    expected_j = rows(out / "joints.csv")
    for i, k in enumerate(levels):
        a = [int(r["alarms"]) for r in expected_g if r["arm"] == f"G{k}"]
        b = [int(r["alarms"]) for r in expected_j if float(r["alpha"]) == k / 1000]
        # 每种关节内两种方案只改变阈值，较小的报警集合须包含在较大的集合内。
        need(
            np.array_equal(a, global_hits[i])
            and np.array_equal(b, joint_hits[i])
            and np.array_equal(common[i], np.minimum(a, b)),
            "Joint decisions differ",
        )
        n = int(common[i].sum())
        yield k / 1000, sum(a), sum(b), n, sum(a) - n, sum(b) - n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["alpha", "G", "J", "both", "only_G", "only_J"])
    writer.writerows(audit(parser.parse_args().run))
