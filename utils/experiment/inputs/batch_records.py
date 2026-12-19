"""从登记来源、独立基准和工作副本核对输入。批次只引用上游明细。"""

from hashlib import sha256
import json
from utils.io import need
from . import acceptance, dependencies, reconstruction
from .acceptance import compare
from .build import fingerprint
from .manifests import OFFSETS, SCREENING
from .reconstruction import MISSING
from .verify_replay import load_reference


def versions(conditions):
    return [
        (condition, draw)
        for condition in conditions
        for draw in ((None,) if condition == "C0" else (1, 2, 3))
    ]


def identity(row):
    return tuple(row[k] for k in ("split", "video", "anchor", "condition", "draw"))


def check_members(members, versions, rows):
    """笛卡尔积给出独立的预期集合。先检查重复，再检查差集。"""
    expected = {(*clip, c, draw) for clip in members for c, draw in versions}
    need(len(expected) == len(members) * len(versions), "Duplicate requested identity")
    actual = {}
    for i, row in enumerate(rows):
        key = identity(row)
        need(
            key not in actual,
            f"inputs[{i}]: expected unique member, got duplicate {key}",
        )
        need(key in expected, f"inputs[{i}]: unexpected member {key}")
        actual[key] = row
    if missing := expected - actual.keys():
        raise ValueError(
            f"Expected member {min(missing)}, got absent. Missing {len(missing)}"
        )
    need(len({r["input_id"] for r in rows}) == len(rows), "Repeated input_id")
    return actual


def check_reference(config, root, ref, members, requested, rng, scan, *, special=False):
    raw = ref.read_bytes()
    receipt = json.loads(raw)
    scan["sha256"] = sha256(raw).hexdigest()
    compare("receipt", fingerprint(receipt), ref.stem)
    spec = receipt["experiment"]
    opts = spec["p0"]
    compare("split", opts["splits"], [members[0][0]])
    compare("mode", opts["mode"], "Verify")
    compare("schema", spec["schema"], "atsr.experiment.v2")
    original = opts.get("conditions", ["C14"])
    keep = set(original) & set(requested)
    need(keep, "Receipt outside requested range")
    source, cfg, artifacts, base, link = load_reference(
        config,
        ref,
        related=True,
        batch_conditions=keep,
        snapshot=receipt,
        own_protocol=special,
    )
    need(root == artifacts, "Different shared directory")
    compare(
        "accepted scope",
        base["scope"],
        "synthetic-Verify" if source.synthetic else "registered-Verify",
    )
    stage = base["stage"]
    need(
        (stage == "c14") == special and stage in ("missing", "paired", "c14"),
        "C14 special must be separate",
    )
    if special:
        need(
            members[0][0] == "validation" and original == ["C14"],
            "Expected validation C14 special",
        )
    if not base.get("uniform_only"):
        need(
            link["binding"]
            in acceptance.consumers(root / "Verify/accepted", active=True),
            "Superseded generation",
        )
    compare("registered roster", sorted(source.members()), members)
    registered = base["versions"]["protocol"]
    if special:
        rng = registered
        expected = dict(
            state="passed",
            validation_evidence=not source.synthetic,
            quantitative_versions=0,
            expected=3 * len(members),
            checked=3 * len(members),
        )
        compare("C14 special", base["layout"]["metadata"]["special"], expected)
    elif keep == {"C0"}:
        compare("clean version", registered["version"], rng["version"])
    else:
        compare("requested protocol", registered, rng)
    declared = ["C13"] if base.get("uniform_only") else original
    check_members(members, versions(declared), base["inputs"])
    # 缺失阶段可同时登记等待偏移的筛选占位。最终覆盖检查只接受实存行。
    rows = [
        r
        for r in base["inputs"]
        if r["condition"] in keep and r["state"] != "awaiting_offset"
    ]
    selected = dependencies.subset(base, rows)
    if not rows:
        return selected, link
    broken: dict = {}

    def fail(row, exc):
        if row is not None:
            scan["blocked"].append(identity(row))
        scan["errors"].append(str(exc))

    dependencies.confirm(
        root, selected, on_error=lambda key, exc: broken.setdefault(key, exc)
    )
    for row, clip, obs, truth in reconstruction.rebuild_batch(
        source, cfg, root, selected, mode="Verify", from_seal=True, on_error=fail
    ):
        try:
            compare(
                "seed",
                row["seed"],
                None if row["draw"] is None else rng["seeds"][row["draw"] - 1],
            )
            compare("label", clip.name, selected["sources"][row["source_id"]]["sample"])
            for key in sorted(dependencies.depends(row)):
                if key in broken:
                    raise ValueError(f"{key}: {broken[key]}")
            reconstruction.check_cache(root, row, obs, truth)
        except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
            fail(row, exc)
        else:
            scan["checked"].append(identity(row))
    compare(
        "independent replay", len(scan["checked"]) + len(scan["blocked"]), len(rows)
    )
    return selected, link


def collect(bases, members, versions):
    by_id: dict = {}
    originals: dict = {}
    sparse: dict = {k: {} for k in acceptance.KINDS}
    for base in bases:
        for k, v in base["sources"].items():
            compare("original", v, originals.setdefault(k, v))
        for kind, records in base["sparse"].items():
            for k, v in records.items():
                compare(kind, v, sparse[kind].setdefault(k, v))
        for r in base["inputs"]:
            compare("reused input", r, by_id.setdefault(r["input_id"], r))
    compare(
        "original members",
        sorted((r["split"], r["video"], r["anchor"]) for r in originals.values()),
        members,
    )
    rows = acceptance.by_identity(by_id.values())
    check_members(members, versions, rows)
    masks: dict = {}
    groups: dict = {}
    for row in rows:
        c = row["condition"]
        key = row["source_id"], row["draw"]
        if c in OFFSETS:
            group = "uniform" if c == "C13" else "weighted"
            ids = (row["off_id"], row["direction_id"])
            compare(
                f"shared order and directions {key}",
                ids,
                groups.setdefault((*key, group), ids),
            )
            for role, mid in zip(SCREENING, row["screening"], strict=True):
                compare(
                    f"shared {role} {key}", mid, masks.setdefault((*key, role), mid)
                )
        if c in MISSING:
            role = MISSING[c]
            compare(
                f"applied {role} {key}",
                row["miss_id"],
                masks.setdefault((*key, role), row["miss_id"]),
            )
    pairs = dependencies.compare_pairs(rows, sparse["off_id"])
    if {"C4", "C13"} <= {c for c, _ in versions}:
        compare("C4/C13 paired count", len(pairs), len(members) * 3)
        need(all(r["state"] == "passed" for r in pairs), "Failed C4/C13 checks")
    return rows, originals, sparse, pairs
