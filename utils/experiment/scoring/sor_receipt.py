"""P3 独立复评。只与外部已登记的结果比较，绝不从待验文件生成预期摘要。"""

from pathlib import Path
from uuid import uuid4

from utils.io import need, sha, save
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..pad_contract import ROOT, checked_bytes, checked_json, checked_ref, key


def destination(run, output_root):
    base = run.parents[1]
    root = base if output_root is None else output_root.resolve() / "Verify"
    need(
        root.resolve() == root
        and not root.is_relative_to(run)
        and all((root / k).resolve() == root / k for k in ("scores", "score-seals")),
        "Unexpected SOR score location",
    )
    dest = root / "scores" / uuid4().hex
    dest.mkdir(parents=True)
    return dest


def pointer(report):
    return report.parents[2] / "score-seals" / (report.parent.name + ".ref")


def versions(stage):
    # 复用判断只绑定该入口实际采用的评分模块，预测版本另经逐层验封。
    shared = {"sor_receipt", "sor"}
    if stage != "alarms":
        shared.update(("sor_stage", "sor_references", "sor_legacy"))
    if stage not in ("alarms", "offsets"):
        shared.add("sor_blce")
    extras = {
        "alarms": (),
        "offsets": ("sor_offsets", "pad_transitions"),
        "blce": (),
        "ranking": ("sor_ranking",),
        "gate": ("sor_gates",),
        "sweep": ("sor_sweep",),
        "writeback": ("sor_writeback", "sor_gates"),
        "topk": ("sor_writeback", "sor_gates", "sor_topk"),
        "matched": (
            "sor_writeback",
            "sor_gates",
            "sor_topk",
            "sor_matched",
            "sor_selection",
            "sor_expectation",
        ),
    }
    if stage not in ("alarms", "offsets", "blce", "topk"):
        shared.update(("sor_quality", "sor_offsets"))
    shared.update(extras[stage])
    paths = {f"experiment/scoring/{k}.py" for k in shared}
    if stage not in ("alarms", "blce", "topk"):
        paths.update(("experiment/scoring/pad.py", "readers/anatomy.py"))
    return {path: sha(ROOT / "utils" / path) for path in sorted(paths)}


def files(report, record):
    if "stage" not in record:
        return
    need(Path(record["details"]).name == "clips.json", "Unexpected score details")
    clips = checked_json(report.parent / "clips.json", record["details_sha256"])
    need(len(clips) == record["actual"], "Wrong SOR detail count")
    if record["stage"] == "sweep":
        folder = report.parent / "errors"
        names = {key(c["token"]) + ".npz" for c in clips}
        need(
            folder.resolve() == folder
            and len(names) == len(clips)
            and names == {p.name for p in folder.iterdir()},
            "Wrong A2 error inventory",
        )
        for c in clips:
            checked_bytes(folder / (c["token"] + ".npz"), c["error_sha256"])


def identity(field, value):
    """只忽略已验封的 runs 上层物理位置，保留运行名、封存摘要和全部配置。"""
    if field == "seals":
        result = {}
        for method, seal in value.items():
            run = Path(seal["run"])
            need(run.is_absolute() and run.parent.name == "runs", "Wrong sealed run")
            result[method] = dict(seal, run=run.name)
        return result
    if field == "comparisons":
        return [dict(peer, seals=identity("seals", peer["seals"])) for peer in value]
    if field == "writeback":
        return dict(value, seals=identity("seals", value["seals"]))
    return value


def audit(record, comparison):
    path, digest = comparison
    path = path.absolute()
    need(
        path.name == "verification.json" and path.resolve() == path, "Wrong score path"
    )
    ref = pointer(path)
    if digest is None or ref.exists() or ref.is_symlink():
        registered = checked_ref(ref)
        if digest is not None:
            compare("score registration", registered, digest)
        digest = registered
    previous = checked_json(path, digest)
    need(
        previous["ok"] is True and previous["formal"] is False,
        "Not a successful Verify score",
    )
    files(path, previous)
    # 旧回执没有分层评分指纹，须提供独立摘要，并按当前封存重算全部实质内容。
    # 不比较执行时刻、输出路径等外层记录。
    fields: tuple[str, ...] = (
        "schema",
        "mode",
        "entry",
        "stage",
        "scope",
        "public",
        "config",
        "config_sha256",
        "seal_sha256",
        "seals",
        "source",
        "preparation_sha256",
        "writeback",
        "comparisons",
        "peer",
        "policies",
        "expected",
        "actual",
        "details_sha256",
        "rounds",
        "report",
    )
    if "score_versions" in previous:
        fields += ("score_versions",)
    for k in fields:
        need((k in previous) == (k in record), f"Missing score field {k}")
        if k not in record:
            continue
        old, new = identity(k, previous[k]), identity(k, record[k])
        if fingerprint(old) != fingerprint(new):
            compare("score " + k, old, new)
            raise ValueError("Score representation differs: " + k)
    return digest


def publish(path, record, comparison):
    record["score_versions"] = versions(record.get("stage", "alarms"))
    files(path, record)
    if comparison is not None:
        record["compared_sha256"] = audit(record, comparison)
    ref = pointer(path)
    ref.parent.mkdir(exist_ok=True)
    save(path, record)
    with ref.open("x") as f:
        f.write(sha(path) + "\n")
    return path
