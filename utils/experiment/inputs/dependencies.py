"""从已验收的有序记录推导工作文件和使用方，不从待修文件反查真值。"""

from pathlib import Path
import json
import hashlib

from utils.io import need, read, sha
from .acceptance import KINDS, compare
from .build import fingerprint
from .offset_inputs import check_groups


def binding_key(kind, record):
    keys = {
        "protocol",
        "data",
        "split",
        "video",
        "anchor",
        "draw",
        "source_id",
        "purpose",
    }
    if kind == "direction_id":
        keys.update({"group", "off_id", "generator", "seed"})
    else:
        keys.add("synthetic")
        if kind == "off_id":
            keys.update({"seed", "screening", "eligible", "generator"})
            if record["group"] == "weighted":
                keys.update({"weights", "weight_version", "weight_sha256"})
    return fingerprint({k: record[k] for k in keys})


def digest(value):
    payload = (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def check_protocol(root, base, conditions):
    """协议登记不从工作副本回写。与首次封存不同，须恢复同版登记再验。"""
    v = base["versions"]
    if conditions == {"C0"}:
        return
    rng = v["protocol"]
    key = [base["scope"] == "synthetic-Verify", rng["version"]]

    def check(section, identity, expected):
        path = (
            root / "Verify" / section / "protocols" / (fingerprint(identity) + ".json")
        )
        need(path.resolve() == path, f"Unregistered protocol path {path}")
        compare(
            f"{section} protocol {path} (restore registered version)",
            read(path),
            expected,
        )

    implementation = {
        k: v["generator"][k]
        for k in ("manifests.py", "streams.py", "missing.py", "build.py")
    }
    check("missing", key, dict(protocol=rng, implementation=implementation))
    if "whole_window.py" in v["generator"]:
        check("missing", key + ["Part-20f"], v["generator"])
    if base["stage"] == "paired":
        check("offsets", key, v["generator"])
        check("directions", rng["version"], v["direction_generator"])


def documents(baseline):
    for kind, items in baseline["sparse"].items():
        for key, record in items.items():
            compare(kind, record[kind], key)
            compare(
                kind, fingerprint({k: v for k, v in record.items() if k != kind}), key
            )
            directory = Path("Verify") / KINDS[kind]
            ref = directory.parent / "bindings" / (binding_key(kind, record) + ".json")
            file = directory / (key + ".json")
            checksum = digest(record)
            yield key, str(file), record, checksum
            entry = {kind: key, "sha256": checksum}
            yield key, str(ref), entry, digest(entry)


def confirm(root, baseline, *, on_error=None):
    if "summary" in baseline:
        relative, _, checksum = baseline["summary"]
        compare(relative, sha(root / relative), checksum)
    for key, relative, expected, checksum in documents(baseline):
        try:
            path = root / relative
            need(path.resolve() == path, f"Unexpected path: {relative}")
            compare(relative, read(path), expected)
            compare(relative, sha(path), checksum)
        except (ValueError, OSError, TypeError, KeyError) as exc:
            if on_error is None:
                raise
            on_error(key, exc)


def depends(row):
    return set(row["screening"]) | {row.get(k) for k in KINDS if row.get(k)}


def compare_pairs(rows, selected):
    groups: dict = {}
    for row in rows:
        if row["state"] == "verified":
            members = groups.setdefault((row["source_id"], row["draw"]), {})
            existing = members.setdefault(row["condition"], row)
            compare("paired condition", row["input_id"], existing["input_id"])
    paired = dict(
        inputs=[r for group in groups.values() for r in group.values()],
        selections=list(selected.values()),
        pairs=[],
    )
    check_groups(paired)
    return paired["pairs"]


def subset(baseline, rows):
    keys = set().union(*(depends(r) for r in rows))
    sparse = {
        kind: {k: v for k, v in docs.items() if k in keys}
        for kind, docs in baseline["sparse"].items()
    }
    return dict(baseline, inputs=rows, sparse=sparse)


def weight_change(batches, approval, report):
    """核对合成权重批准摘要，均匀组单独使用时不打开加权文件。"""
    status = source_status(batches, report)
    proceed = all(r["paired"] for r in status.values())
    training_failed = not status.get("train", {}).get("human", True)
    mismatched = set()
    upgrade = False
    has_weighted = False
    issue = None
    for _, _, _, baseline, ref in batches:
        weights = {
            r["weight_sha256"]: r["weight_version"]
            for r in baseline["sparse"]["off_id"].values()
            if r["group"] == "weighted"
        }
        if not weights:
            continue
        has_weighted = True
        path = baseline.get("weight_path")
        actual = sha(path) if path and path.is_file() else None
        if set(weights) == {actual}:
            need(
                approval is None or approval == actual,
                "Approval differs from active weights",
            )
            continue
        mismatched.add(ref["binding"])
        report["differences"].append(
            dict(
                file=str(path),
                resource="weights",
                expected=sorted(weights),
                actual=actual,
                difference="weighted dependency changed or missing",
            )
        )
        if (
            proceed
            and approval is not None
            and actual == approval
            and ref == batches[0][4]
            and baseline["stage"] == "paired"
        ):
            from .selection import check_weights

            try:
                data = read(path)
                item = next(
                    r
                    for r in baseline["sparse"]["off_id"].values()
                    if r["group"] == "weighted"
                )
                check_weights(data, len(item["weights"]))
                need(
                    data["version"] not in weights.values(),
                    "Expected a new fixture weight version",
                )
                upgrade = True
            except (ValueError, TypeError, KeyError) as exc:
                issue = str(exc)
    upgrade = upgrade and len(mismatched) == 1
    need(approval is None or has_weighted, "No weighted conditions in scope")
    if proceed and (not mismatched or upgrade):
        return upgrade
    for src, cfg, root, base, ref in batches:
        changed = ref["binding"] in mismatched
        unaffected = []
        for row in base["inputs"]:
            weighted = (
                row.get("off_id")
                and base["sparse"]["off_id"][row["off_id"]]["group"] == "weighted"
            )
            if (
                not status[row["split"]]["paired"]
                or weighted
                and (training_failed or changed)
            ):
                report["blocked"].append(describe(row))
            else:
                unaffected.append(row)
        check_independent(src, cfg, root, base, unaffected, report)
    raise ValueError(
        issue
        or "Blocked source or weight dependencies. Restore registered inputs or supply approved synthetic weights"
    )


def source_status(batches, report):
    """并集只包含实际相关分路。发现源故障时，独立通过的分路仍可另行使用。"""
    status: dict = {}
    seen = set()
    for src, _, _, base, _ in batches:
        for row in base["sources"].values():
            status.setdefault(
                row["split"], dict(human=True, ball=True, labels=True, paired=True)
            )
        for issue in src.source_differences(base["sources"]):
            if fingerprint(issue) in seen:
                continue
            seen.add(fingerprint(issue))
            report["differences"].append(issue)
            role = issue["resource"]
            branch = status[issue["split"]]
            branch["paired"] = False
            if role in branch:
                branch[role] = False
            else:
                branch["human"] = branch["ball"] = False
    report["status"] = status
    return status


def check_independent(src, cfg, root, base, rows, report):
    from .reconstruction import check_cache, rebuild_batch

    if not rows:
        return
    safe = subset(base, rows)
    safe["sources"] = {r["source_id"]: base["sources"][r["source_id"]] for r in rows}
    source = src.for_splits({r["split"] for r in rows})
    for row, _, obs, truth in rebuild_batch(
        source, cfg, root, safe, mode="Verify", from_seal=True
    ):
        try:
            confirm(root, subset(safe, [row]))
            check_cache(root, row, obs, truth)
        except (ValueError, TypeError, OSError, KeyError, IndexError) as exc:
            report["blocked"].append(describe(row))
            report["differences"].append(
                dict(
                    resource="cache",
                    input_id=row["input_id"],
                    expected="registered input",
                    actual=str(exc),
                )
            )
        else:
            report["reused"].append(describe(row))


def describe(row):
    return {
        k: row[k]
        for k in ("split", "video", "anchor", "draw", "condition", "input_id")
        if k in row
    }


def reassemble(base):
    """按首次验收顺序还原汇总，重新计算计数与配对，不读受损件。"""
    from .acceptance import SUMMARY_FIELDS
    from .manifests import totals
    from .selection import summarize_selections
    from .whole_window import window_totals

    result = base["layout"]["metadata"].copy()
    for name, keys in base["layout"]["order"].items():
        items = (
            {r["input_id"]: r for r in base["inputs"]}
            if name == "inputs"
            else base["sparse"][SUMMARY_FIELDS[name]]
        )
        result[name] = [items[key] for key in keys]
    if "selections" in result:
        result["totals"] = list(summarize_selections(result["selections"]))
        result["pairs"] = []
        check_groups(result)
    elif "special" in result:
        checked = base["stage"] == "c14"
        result["totals"] = window_totals(
            result["originals"], result["manifests"], [], result["inputs"], checked
        )
        if checked:
            result["manifests"] = [
                dict(
                    {k: v for k, v in m.items() if k != "added"},
                    added_count=len(m["added"]),
                    detail=f"Verify/missing/manifests/{m['miss_id']}.json",
                    sha256=digest(m),
                )
                for m in result["manifests"]
            ]
    else:
        result["totals"] = totals(result["manifests"])
    return result
