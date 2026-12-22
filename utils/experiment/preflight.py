"""只读计划。适配器提供拓扑有序的任务和工作量，回执仅限内联的合成摘要。"""

import argparse
from hashlib import sha256
import json
import re
import sys

_INVENTORY_FIELDS = frozenset(
    {"mode", "identity", "complete", "expected_sha256", "observed_sha256"}
)


def digest(value):
    body = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(body.encode()).hexdigest()


def _inspect(row, expected):
    if not isinstance(row, dict):
        return "damaged"
    # 旧来源、资格或授权不能借附加字段覆盖合成用途。缺项也不能冒充已声明缺件。
    if row.keys() - _INVENTORY_FIELDS or row.get("mode") != "synthetic-Verify":
        return "ineligible"
    if row.keys() != _INVENTORY_FIELDS or type(row["complete"]) is not bool:
        return "damaged"
    pin = row["expected_sha256"]
    if not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{64}", pin):
        return "damaged"
    if row["identity"] != expected:
        return "wrong_version"
    if row["observed_sha256"] is None:
        return "declared_missing"
    if row["observed_sha256"] != pin or not row["complete"]:
        return "damaged"
    return "reusable"


def plan(role, requests=None, inventory=None, *, adapter=None):
    """inventory 以任务名为键。外部核验器提供预期和复查摘要，不在此读取产物。"""
    if role not in ("inputs", "predict", "score", "train"):
        raise ValueError("Unknown role")
    if requests is None:
        requests = ["train" if role == "train" else "all"]
    if (
        not isinstance(requests, list)
        or not requests
        or not all(isinstance(q, str) and q for q in requests)
    ):
        raise ValueError("Invalid request")
    if role == "train" and set(requests) != {"train"}:
        raise ValueError("Training only accepts train")
    if inventory is None:
        inventory = {}
    if not isinstance(inventory, dict):
        raise ValueError("Expected a task inventory")
    if adapter is None:
        from .preflight_volleyball import expand as adapter
    tasks, summary, sources = adapter(sorted(set(requests)))
    if not tasks or set(inventory) - tasks.keys():
        raise ValueError("Empty scope or unrelated inventory")
    results = {}
    for name, spec in tasks.items():
        parents = spec["depends"]
        upstream = {p: results[p]["output"] for p in parents}
        identity = digest(["synthetic-Verify.v1", name, spec, upstream])
        status = "missing" if spec["role"] == "source" else "unbuilt"
        if name in inventory:
            status = _inspect(inventory[name], identity)
        blockers = [p for p in parents if results[p]["status"] != "reusable"]
        output = None
        if status == "reusable":
            if blockers:
                status = "blocked"
            else:
                output = digest([identity, inventory[name]["observed_sha256"]])
        results[name] = dict(
            **spec,
            identity=identity,
            status=status,
            output=output,
            blocked_by=blockers,
            invalidates=[],
        )
    for name, task in reversed(results.items()):
        impacted = {name, *task["invalidates"]}
        for parent in task["depends"]:
            row = results[parent]
            row["invalidates"] = sorted(impacted.union(row["invalidates"]))
    return dict(
        mode="synthetic-Verify",
        formal_eligible=False,
        execution=False,
        role=role,
        requests=sorted(set(requests)),
        sources=sources,
        workload=summary,
        tasks=results,
        selected=[k for k, v in results.items() if v["role"] == role],
        restart_at=[
            k
            for k, v in results.items()
            if not v["blocked_by"] and v["status"] != "reusable"
        ],
        stops=[
            "Formal disabled",
            "Training disabled",
            "No approved run scope",
            "No registered device or precision",
            "Synthetic summaries only",
        ],
    )


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate inventory key")
    return dict(pairs)


def dispatch(role):
    """进入任何旧分派前拦截新执行请求。历史 Verify 的凭据核验仍出具拒绝回执。"""
    args = sys.argv[1:]
    flags = {arg.partition("=")[0].lower() for arg in args}
    mode_values = {
        (
            arg.partition("=")[2]
            if "=" in arg
            else args[i + 1]
            if i + 1 < len(args)
            else ""
        ).lower()
        for i, arg in enumerate(args)
        if arg.partition("=")[0].lower() == "--mode"
    }
    if mode_values.intersection({"formal", "train", "training"}) or flags.intersection(
        {
            "--formal",
            "--run-formal",
            "--train",
            "--start-training",
            "--execute",
            "--start-formal",
        }
    ):
        print(
            "Formal execution and training are disabled. Use --preflight-plan.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if "--require-formal" in flags and not flags.intersection(
        {"--recognition-model", "--check-mpgcn-frozen", "--admit-recognition"}
    ):
        print("No approved Formal credentials.", file=sys.stderr)
        raise SystemExit(2)
    if "--preflight-plan" not in flags and role != "train":
        return False
    parser = argparse.ArgumentParser(
        allow_abbrev=False, description="只读预检，禁止执行"
    )
    parser.add_argument("--preflight-plan", action="store_true", required=True)
    parser.add_argument("--request", action="append")
    parser.add_argument("--inventory-json", default="{}")
    options = parser.parse_args(args)
    try:
        inventory = json.loads(options.inventory_json, object_pairs_hook=_unique)
        if not isinstance(inventory, dict):
            raise ValueError("Expected an inventory object")
        report = plan(role, options.request, inventory)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return True
