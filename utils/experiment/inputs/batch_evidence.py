"""分开记录本批实测、历史证据索引与尚未执行的正式放行条件。"""

from pathlib import Path
from hashlib import sha256
import json

from utils.io import need
from .manifests import OFFSETS

CASES = (
    *(f"A{i:02}" for i in range(1, 15)),
    "A-joint",
    "raw-routes",
    "table21",
    "B1",
    "B2",
    "B3",
    "six-levels",
    "leave-one-out",
    "alerts",
    "pre-mask",
    "B2-decision",
    "B2-freeze",
    "B2-validation",
    "C14-special",
    *(f"T{i:02}" for i in range(1, 26)),
    "T01-extension",
    "T22-extension",
    "T25a",
    "T25b",
    "T25c",
    "weight-isolation",
    "recovery",
    "truth-isolation",
    "composite-replay",
    "table30",
    "C1",
    "figure16",
)
SCOPES = ("synthetic-Verify", "real-verification", "validation-special")


def requirements(plan):
    """按实际用途列出回归范围，单独缺失、均匀抽样不引入训练选档。"""
    conditions = set(plan["conditions"])
    requested = conditions.intersection(OFFSETS)
    required = {
        "raw-routes",
        "table21",
        "A-joint",
        "table30",
        "C1",
        "T17",
        "T18",
        "T19",
        "T21",
        "T22",
        "T22-extension",
        "T23",
        "truth-isolation",
        "recovery",
        *(f"A{i:02}" for i in range(1, 15)),
    }
    if conditions != {"C0"}:
        required.update({"T01", "T01-extension", "T02"})
    if plan["split"] == "validation" and "2.3A2" in {
        e["experiment"] for e in plan["experiments"]
    }:
        required.add("T03")
    if requested or conditions.intersection({"C1", "C2", "C15"}):
        required.update({"T04", "T05"})
    if "C14" in conditions:
        required.update({"T06", "T07", "C14-special"})
    if requested:
        required.update(
            {
                *(f"T{i:02}" for i in range(8, 17) if i != 12),
                "weight-isolation",
                "T25",
                "T25a",
                "T25b",
                "T25c",
            }
        )
        if plan["split"] == "test":
            required.update({"T24", "figure16"})
    if conditions.intersection({"C5", "C6", "C7"}):
        required.update({"T20", "composite-replay"})
    if requested - {"C13"}:
        required.update(
            {
                "T12",
                "B1",
                "B2",
                "B3",
                "six-levels",
                "leave-one-out",
                "alerts",
                "pre-mask",
                "B2-decision",
                "B2-freeze",
                "B2-validation",
            }
        )
    return sorted(required)


def gates(plan, special=False):
    """正式证据不能由 Verify 的条数、日志或人工填写的通过标志替代。"""
    weighted = bool(set(plan["conditions"]) & (set(OFFSETS) - {"C13"}))
    required = requirements(plan)
    if special and "C14-special" not in required:
        required.append("C14-special")
    formal = [
        "formal_raw",
        "formal_regressions",
        "formal_replay",
        "formal_manifests",
        "formal_observable",
        "formal_truth",
    ]
    if weighted:
        formal.extend(["B2-decision", "B2-freeze", "B2-validation"])
    if "C14-special" in required:
        formal.append("formal_special")
    checks = [
        "members",
        "dependencies",
        "replay",
        "manifests",
        "observable",
        "truth",
        "publication",
    ]
    if {"C4", "C13"} <= set(plan["conditions"]):
        checks.append("paired")
    if "T24" in required:
        checks.append("distribution")
    if special:
        checks.append("special")
    return dict(
        required_cases=required,
        formal_gaps=formal,
        verify_gaps=checks,
        missing_conditions=plan["conditions"].copy(),
        formal_allowed=False,
        formal_records=None,
        formal_mode="disabled",
        real_b2="待研究决策" if weighted else "not_applicable",
        real_validation="待研究决策" if weighted else "not_applicable",
        real_raw="not_run",
        formal_regressions="not_run",
        formal_replay="not_run",
        formal_manifests="not_run",
        formal_observable="not_run",
        formal_truth="not_run",
        real_special="not_run" if "C14-special" in required else "not_applicable",
    )


def catalog(path: Path | None):
    cases: dict = {k: dict(state="not_run", references=[]) for k in CASES}
    index: dict = dict(cases=cases)
    if path is None:
        return index
    data = path.read_bytes()
    spec = json.loads(data)
    need(
        isinstance(spec, dict)
        and set(spec) == {"items"}
        and isinstance(spec["items"], list),
        "Expected evidence items",
    )
    index.update(path=str(path.resolve()), sha256=sha256(data).hexdigest())
    files = {}
    for item in spec["items"]:
        need(
            set(item) == {"case", "scope", "path", "sha256", "locator"}
            and all(isinstance(v, str) and v.strip() for v in item.values()),
            "Invalid evidence fields",
        )
        case = item["case"]
        need(case in cases and item["scope"] in SCOPES, f"Unknown case or scope {case}")
        file = (path.parent / item["path"]).resolve()
        if file not in files:
            raw = file.read_bytes()
            files[file] = sha256(raw).hexdigest(), raw.decode("utf-8")
        digest, content = files[file]
        need(
            digest == item["sha256"],
            f"Changed evidence {case}: expected {item['sha256']}, got {digest}",
        )
        need(
            item["locator"] in content,
            f"Missing evidence locator {case}: {item['locator']}",
        )
        cases[case]["references"].append(dict(item, path=str(file)))
        cases[case]["state"] = "indexed"
    return index


def record_checks(report, body):
    """仅标记本次确实执行的检查，限定在实测成员，不推断其余子例通过。"""
    rows = body["inputs"]
    plan = report["plan"]
    cases = report["evidence"]["cases"]

    def checked(case, what):
        cases[case].update(state="verified", scope=report["scope"], check=what)

    for k in ("table30", "C1"):
        checked(k, "input fields and registered sparse records only")
    complete = (
        report["scope"] == "registered-Verify"
        and plan["clips"] == plan["protocol_clips"]
        and {"C4", "C13"} <= set(plan["conditions"])
        and set(body["distribution"] or {}) == {"weighted", "uniform"}
        and len(body["pairs"]) == 3 * plan["clips"]
        and all(len(v["rounds"]) == 3 for v in body["distribution"].values())
    )
    if body["distribution"]:
        for group, stats in body["distribution"].items():
            need(
                all(r["members"] == plan["clips"] for r in stats["rounds"]),
                f"Incomplete {group}",
            )
        for k in (
            ("figure16", "T24")
            if complete or report["scope"] == "synthetic-Verify"
            else ()
        ):
            checked(
                k,
                "unique manifests, observed point counts and rates for requested groups",
            )
    if {"C5", "C6", "C7"}.intersection(plan["conditions"]):
        checked(
            "composite-replay",
            "reconstruction and array comparison for requested combinations",
        )
    if report["scope"] == "registered-Verify":
        if "b2" in report:
            for k in ("B2-decision", "B2-freeze", "B2-validation"):
                checked(
                    k,
                    "registered B2 decision, frozen estimate and fixed threshold validation",
                )
        report["gates"]["real_raw"] = "verified"
        checked(
            "raw-routes",
            "registered source alignment and paired observations for this split",
        )
    if "special" in report:
        checked("C14-special", "separate validation replay")
        if report["special"]["validation_evidence"]:
            report["gates"]["real_special"] = "verified"
    scopes = report["actual"]["experiments"]
    if {"1.3A", "2.3A2"} <= scopes.keys():
        a, b = (set(scopes[x]["members"]) for x in ("1.3A", "2.3A2"))
        need(
            a < b and len(a) == 7 * plan["clips"] and len(b) == 10 * plan["clips"],
            "Validation reuse differs",
        )
        checked("T03", "same seven inputs per registered validation clip")
    report["checks"] = dict(
        complete_figure16=complete,
        independent_replay=len(rows),
        observable=len(rows),
        truth=len(rows),
        manifests={
            k: len(body["audit"][k]) for k in ("masks", "selections", "directions")
        },
        paired=len(body["pairs"]) or None,
        scope=report["scope"],
    )


def check_coverage(report, body):
    """只使用本轮核对过的成员和检查结果，索引存在不等于通过。"""
    plan = report["plan"]
    gate = report["gates"]
    checks = report["checks"]
    n = plan["expected_records"]
    paired = checks["paired"] == 3 * plan["clips"]
    verified = {
        "members": not gate["missing_conditions"] and report["actual"]["records"] == n,
        "dependencies": bool(report["upstream"]),
        "replay": checks["independent_replay"] == n,
        "observable": checks["observable"] == n,
        "truth": checks["truth"] == n,
        "manifests": sum(checks["manifests"].values()) > 0
        or plan["conditions"] == ["C0"],
        "paired": paired,
        "distribution": bool(body["distribution"]),
        "special": report.get("special", {}).get("records") == 3 * plan["clips"],
    }
    gate["verify_gaps"] = [k for k in gate["verify_gaps"] if not verified.get(k)]
    need(
        gate["verify_gaps"] == ["publication"],
        f"Missing verification: {gate['verify_gaps']}",
    )
