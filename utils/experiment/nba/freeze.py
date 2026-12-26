"""只用标准库检查已提交的 NBA 冻结记录。无需数据、标签、模型权重或网络。"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = "experiments/nba/frozen"
PROTOCOL = f"{BUNDLE}/protocol.json"
SPLIT = f"{BUNDLE}/split.json"
VERIFICATION = f"{BUNDLE}/verification.json"
UPSTREAM = "models/mpgcn/upstream.json"


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(root=ROOT, *, installed=False):
    """新检出允许作者源码尚未安装，此时只核对固定版本的安装指纹。"""
    root = Path(root)
    expected = (root / BUNDLE / "verification.sha256").read_text().strip()
    if _hash(root / VERIFICATION) != expected:
        raise ValueError("NBA verification digest mismatch")
    receipt = json.loads((root / VERIFICATION).read_bytes())
    sources = receipt["sources"]
    required = {
        PROTOCOL,
        SPLIT,
        UPSTREAM,
        "experiments/nba/experiment.yaml",
        "config/nba/mpgcn.yaml",
        "utils/experiment/nba/freeze.py",
    }
    if (
        not required.issubset(sources)
        or receipt["status"] != "verified"
        or not receipt["protocol_frozen"]
        or receipt["mode"] != "Verify"
        or any(
            receipt[k]
            for k in ("formal", "official_test", "labels", "training_started")
        )
    ):
        raise ValueError("Invalid NBA freeze provenance")
    if _hash(root / UPSTREAM) != sources[UPSTREAM]:
        raise ValueError("MP-GCN upstream changed")
    upstream = json.loads((root / UPSTREAM).read_bytes())
    external = {
        "models/mpgcn/" + k: v["installed_sha256"] for k, v in upstream["files"].items()
    }
    missing = []
    for name, digest in sources.items():
        path = root / name
        if name in external:
            if external[name] != digest:
                raise ValueError(f"Upstream identity mismatch: {name}")
            if not installed and not path.exists():
                missing.append(name)
                continue
        if not path.is_file() or _hash(path) != digest:
            raise ValueError(f"Frozen NBA dependency changed: {name}")
    protocol = json.loads((root / PROTOCOL).read_bytes())
    split = json.loads((root / SPLIT).read_bytes())
    if (
        protocol["status"] != "Frozen"
        or protocol["schema"] != "atsr.nba.protocol.v1"
        or protocol["upstream_commit"] != upstream["commit"]
        or sources[SPLIT] != receipt["training"]["split_sha256"]
        or protocol["split"] != split["version"]
        or protocol["calibration"] != receipt["calibration"]
        or protocol["training"] != receipt["training"]
        or len(protocol["comparisons"]) != receipt["matrix"]["comparisons"]
    ):
        raise ValueError("Inconsistent NBA freeze records")
    return dict(
        protocol=protocol["id"],
        status=protocol["status"],
        verification=expected,
        sources=len(sources),
        upstream_by_manifest_only=len(missing),
    )


if __name__ == "__main__":
    print(json.dumps(check(), ensure_ascii=False, indent=2))
