"""只读核验弱监督 Volleyball v1 的协议、划分、回执与来源。"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WS = "experiments/volleyball-weak"
CODE = "utils/experiment/volleyball_weak/freeze"
FOLDER = f"{WS}/frozen"
READY = f"{WS}/results/ws-readiness-20261227/receipt.json"
APPROVED = "179651caaad89e84f1936c3aa32516b0a80e2ab44cb844f5b972ff26d78d9946"
UPSTREAM = "models/mpgcn/upstream.json"
ROSTER = "utils/readers/volleyball_clips.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def ensure(ok, name):
    if not ok:
        raise ValueError(f"WS freeze mismatch: {name}")


def partition(keys):
    return {
        "videos": sorted({int(k.split("-")[0]) for k in keys}),
        "clips": len(keys),
        "ordered_keys_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
    }


def _check_split(roster, split, plan):
    seen = set()
    ensure(
        set(split["parts"]) == set(plan) == {"train", "validation", "test"}, "splits"
    )
    for name, item in split["parts"].items():
        ids = item["videos"]
        ensure(not seen.intersection(ids), "overlapping videos")
        seen.update(ids)
        keys = [f"{v}-{a}" for v in ids for a in sorted(roster[str(v)])]
        ensure(
            [len(ids), len(keys)] == plan[name]
            and item == partition(keys)
            and len(set(keys)) == len(keys),
            name,
        )
    ensure(set(map(str, seen)) == set(roster), "incomplete roster")


def check(root=ROOT, *, installed=False, bundle=None):
    """默认可在未安装作者模型的检出目录核对，正式环境须传 installed=True。"""
    root = Path(root)
    folder = root / FOLDER if bundle is None else Path(bundle)
    for name in (
        "verification.sha256",
        "verification.json",
        "protocol.json",
        "split.json",
    ):
        path = folder / name
        ensure(path.is_file() and not path.is_symlink(), name)
    stamp = (folder / "verification.sha256").read_text().strip()
    ensure(digest(folder / "verification.json") == stamp, "verification.sha256")
    cert = read(folder / "verification.json")
    ensure(
        cert["schema"] == "atsr.ws41.freeze.v1"
        and cert["status"] == "verified"
        and cert["protocol_frozen"] is True
        and cert["mode"] == "Verify"
        and all(
            cert[k] is False
            for k in (
                "formal",
                "labels",
                "official_test",
                "training_started",
                "execution_authorized_by_freeze",
            )
        ),
        "freeze boundary",
    )
    ensure(digest(root / READY) == APPROVED == cert["readiness_sha256"], "readiness")
    report = read(root / READY)
    files = cert["sources"]
    required = {
        READY,
        ROSTER,
        UPSTREAM,
        f"{FOLDER}/split.json",
        f"{FOLDER}/protocol.json",
        f"{CODE}/__init__.py",
        f"{CODE}/build.py",
        f"{CODE}/__main__.py",
    }
    ensure(
        required <= files.keys() and report["sources"].items() <= files.items(),
        "incomplete dependencies",
    )
    upstream = read(root / UPSTREAM)
    external = {
        "models/mpgcn/" + k: v["installed_sha256"] for k, v in upstream["files"].items()
    }
    missing = []
    for name, expected in files.items():
        ensure(not Path(name).is_absolute() and ".." not in Path(name).parts, name)
        path = (
            folder / Path(name).name if name.startswith(FOLDER + "/") else root / name
        )
        if name in external:
            ensure(external[name] == expected, "upstream " + name)
            if not installed and not path.exists():
                missing.append(name)
                continue
        ensure(path.is_file() and digest(path) == expected, name)
    spec = read(folder / "protocol.json")
    split = read(folder / "split.json")
    ensure(
        spec["id"] == report["id"] == cert["protocol_id"]
        and spec["status"] == split["state"] == "Frozen"
        and spec["schema"] == "atsr.ws41.protocol.v1"
        and spec["execution_authorized_by_freeze"] is False
        and spec["frozen_at"] == cert["frozen_at"]
        and spec["upstream_commit"] == upstream["commit"]
        and spec["split"] == split["version"] == report["controls"]["split"]
        and split["roster_sha256"] == files[ROSTER]
        and cert["split_sha256"] == files[f"{FOLDER}/split.json"]
        and cert["protocol_sha256"] == files[f"{FOLDER}/protocol.json"],
        "protocol identity",
    )
    _check_split(read(root / ROSTER), split, report["training_plan"]["split"])
    controls = report["controls"].copy()
    ensure(
        controls.pop("mode") == "Verify"
        and spec["controls"] == controls
        and spec["training"] == report["training_plan"]
        and spec["versions"] == report["versions"]
        and spec["comparisons"] == report["comparisons"]
        and spec["common20"]["thresholds"]
        == {"V": controls["detection"]["V"], "R": report["ws20_r"]}
        and spec["component_cutoffs"] == report["component_cutoffs"],
        "approved values",
    )
    return dict(
        protocol=spec["id"],
        status=spec["status"],
        verification=stamp,
        sources=len(files),
        upstream_by_manifest_only=len(missing),
        conditions=len(spec["conditions"]),
        versions=len(spec["versions"]),
        comparisons=len(spec["comparisons"]),
        execution_authorized_by_freeze=False,
    )
