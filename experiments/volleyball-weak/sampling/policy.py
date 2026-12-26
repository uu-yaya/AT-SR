"""从封存的训练统计导出 WS-41 抽样策略。不会打开原始片段或执行抽样。"""

import argparse
import csv
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path

import yaml

from utils.io import need
from utils.readers.anatomy import COCO


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
WS = RESULTS / "ws-verify-20261226"
PROJECT = HERE.parents[5]  # 毕业设计根目录
FS = PROJECT / "论文辅导/codex_outputs/2026-12-19_AT-SR_B2冻结与P0收尾执行/freeze"
DEST = RESULTS / "ws-sampling-20261226"
LEVEL = "P99.9"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False) + "\n").encode()


def check_selection(config):
    need(config["id"] == DEST.name and config["target"] == "WS-41"
         and config["population"] == "train_all_eligible_centers"
         and config["selected_quantile"] == LEVEL and config["same_id"] == "diagnostic_only"
         and config["arms"] == {
             "ws_p999": {"method": "joint_weighted", "source": "WS-41"},
             "position_uniform": {"method": "position_uniform"},
             "fs_p999": {"method": "joint_weighted", "source": "FS-20"},
         }, "Unexpected WS-41 sampling selection")


def sources():
    """先核对封存来源，再读取对应内容。FS 冻结登记的原始路径允许项目根目录迁移。"""
    hashes = {}

    def checked(path, expected=None):
        data = path.read_bytes()
        key = path.relative_to(PROJECT).as_posix()
        hashes[key] = digest(data)
        need(expected is None or expected == hashes[key], f"Source changed: {key}")
        return data

    checked(HERE / "policy.py")
    config = yaml.safe_load(checked(HERE / "selection.yaml"))
    check_selection(config)
    ws = json.loads(checked(WS / "receipt.json", config["ws_receipt_sha256"]))
    need(ws["scope"] == "training_observations_only" and ws["paired_clips"] == 2720
         and ws["selected_quantile"] is None and not ws["labels_used"]
         and not ws["test_evaluated"], "Invalid WS-0 training receipt")

    def training(name):
        return checked(WS / name, ws["files"][name])

    summary = json.loads(training("WS-41/summary.json"))
    need(summary["scope"] == "train" and summary["frames_per_clip"] == 41
         and summary["clips"] == 2720, "Wrong window or split")
    tail, = (t for t in summary["tail_quantiles"] if t["quantile"] == LEVEL)
    need(tail["n"] == summary["counts"]["centers_d"] == sum(tail["counts"])
         and tail["above"] == sum(tail["exceed"])
         == tail["same"] + tail["changed"] + tail["unclear"],
         "WS-41 population or identity strata mismatch")
    table = csv.DictReader(io.StringIO(training("WS-41/joint_weights.csv").decode()))
    rows = [r for r in table if r["quantile"] == LEVEL]
    need([r["name"] for r in rows] == list(COCO)
         and [int(r["joint"]) for r in rows] == list(range(17))
         and [int(r["centers"]) for r in rows] == tail["counts"]
         and [int(r["above"]) for r in rows] == tail["exceed"]
         and [float(r["weight"]) for r in rows] == tail["weights"],
         "WS-41 joint table mismatch")

    reg = json.loads(checked(FS / "registration.json", config["fs_registration_sha256"]))
    decision = json.loads(checked(FS / "decision.json", reg["decision_sha256"]))

    def registered(name):
        row = reg["source_files"][name]
        suffix = Path(row["path"]).parts
        path = PROJECT.joinpath(*suffix[suffix.index("论文辅导"):])
        return json.loads(checked(path, row["sha256"]))

    receipt = registered("receipt")
    evidence = registered("evidence")
    fs = decision["choice"]
    need(receipt["ok"] and receipt["sha256"] == decision["evidence_sha256"]
         == reg["source_files"]["evidence"]["sha256"]
         and decision["action"] == "confirm" and not decision["synthetic"]
         and evidence["ok"] and not evidence["synthetic"]
         and evidence["training_id"] == reg["training_id"]
         and evidence["protocol"]["population"] == "train"
         and evidence["training"]["clips"] == 2720
         and fs in evidence["choices"] and fs["estimate"] == "full_train"
         and fs["level"] == LEVEL and fs["joints"] == list(COCO),
         "FS-20 choice does not match the registered training evidence")
    ref = json.loads(training("FS-20.json"))
    need(ref["centers_d"] == sum(fs["counts"])
         and ref["D"]["above_p999"] == sum(fs["exceed"])
         and ref["D"]["p999"] == fs["threshold"], "FS-20 crosscheck failed")
    return config, tail, fs, hashes


def exact(row):
    """按每个关节自己的合格中心数计算频率，再跨关节归一化。"""
    counts, exceed = row["counts"], row["exceed"]
    need(len(counts) == len(exceed) == len(COCO) and
         all(type(n) is int and type(h) is int and 0 < h <= n
             for n, h in zip(counts, exceed)), "Invalid joint counts")
    freq = [Fraction(h, n) for n, h in zip(counts, exceed)]
    norm = sum(freq)
    weights = [f / norm for f in freq]
    need(list(map(float, freq)) == row["frequencies"]
         and list(map(float, weights)) == row["weights"], "Weight mismatch")
    return weights


def build():
    config, ws, fs, hashes = sources()
    w, f = exact(ws), exact(fs)
    arms = {k: dict(v) for k, v in config["arms"].items()}
    arms["ws_p999"].update(weights=ws["weights"], quantile=LEVEL)
    arms["fs_p999"].update(weights=fs["weights"], quantile=LEVEL, weights_id=fs["weights_id"])
    # 均匀组直接对位置抽样，不读取关节权重。阈值仅作训练统计的溯源信息。
    policy = dict(
        id=config["id"], target="WS-41", joints=list(COCO), arms=arms,
        weighting_unit="eligible_position", transfer_scope="joint_weights_only",
        same_id="diagnostic_only", population=config["population"], selected_quantile=LEVEL,
        description="各关节的权重赋给该关节的每个候选位置，实际入选比例受候选数和抽样约束影响。",
    )
    tab = io.StringIO()
    writer = csv.writer(tab, lineterminator="\n")
    writer.writerow(["coco_id", "joint", "ws_centers", "ws_above", "ws_weight_exact",
                     "ws_weight", "fs_centers", "fs_above", "fs_weight_exact", "fs_weight"])
    for j, name in enumerate(COCO):
        writer.writerow([j, name, ws["counts"][j], ws["exceed"][j], w[j], float(w[j]),
                         fs["counts"][j], fs["exceed"][j], f[j], float(f[j])])
    files = {"policy.json": encode(policy), "joint_weights.csv": tab.getvalue().encode()}
    files["receipt.json"] = encode(dict(
        id=config["id"], scope="training_sampling_policy_only", sources_sha256=hashes,
        source_root="毕业设计", training_clips=2720, comparison="D > threshold_D",
        ws=dict(threshold_D=ws["threshold_D"], centers=sum(ws["counts"]),
                above=ws["above"], same=ws["same"], changed=ws["changed"], unclear=ws["unclear"]),
        fs=dict(threshold_D=fs["threshold"], centers=sum(fs["counts"]),
                above=sum(fs["exceed"]), weights_id=fs["weights_id"]),
        outputs_sha256={name: digest(data) for name, data in files.items()},
        perturbations_generated=False, validation_used=False, test_used=False,
    ))
    files["SHA256SUMS"] = "".join(f"{digest(data)}  {name}\n"
                                    for name, data in sorted(files.items())).encode()
    return files


def verify(folder):
    """从原始训练证据重新生成字节，独立核对浮点权重与精确分数、均匀组隔离。"""
    expected = build()
    need({p.name for p in folder.iterdir()} == set(expected), "Unexpected files")
    for name, data in expected.items():
        path = folder / name
        need(not path.is_symlink() and path.read_bytes() == data, f"Output changed: {name}")
    policy = json.loads(expected["policy.json"])
    need(policy["arms"]["position_uniform"] == {"method": "position_uniform"},
         "Uniform sampling must not depend on a weight table")
    table = list(csv.DictReader(io.StringIO(expected["joint_weights.csv"].decode())))
    for group in ("ws", "fs"):
        raw = [Fraction(int(r[group + "_above"]), int(r[group + "_centers"])) for r in table]
        weights = [Fraction(r[group + "_weight_exact"]) for r in table]
        need(sum(weights) == 1 and all(a * sum(raw) == b for a, b in zip(weights, raw))
             and list(map(float, weights)) == policy["arms"][group + "_p999"]["weights"],
             f"Invalid normalized weights: {group}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["generate", "verify"])
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    if args.action == "generate":
        outputs = build()
        args.out.mkdir(parents=True, exist_ok=False)
        for name, data in outputs.items():
            with (args.out / name).open("xb") as f:
                f.write(data)
    verify(args.out)
    print("WS-41 sampling verified:", args.out)
