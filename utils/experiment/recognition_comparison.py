"""按既有表键规划。公开票据只绑定观测、方法及匿名索引。"""

from hashlib import sha256
from utils.io import need
from . import (
    recognition_contract as rc,
    recognition_execution as execution,
    recognition_table as spec,
    recognition_evidence as ev,
)
from .pad_contract import key
from .inputs.build import fingerprint as fp
from .mpgcn_verify import version
from .predict.mpgcn_frozen import wire

SCHEMA = "atsr.recognition.synthetic.comparison.v1"
CONTROLS = ("Naive-Rep", "Miss-Only")
DIRECT = (rc.CLEAN, rc.RAW, rc.FULL)
ORDER = (*DIRECT, *CONTROLS, "Mask-Only", "w/o ITRC", "w/o SCG", "w/o OFMR", "w/o RMFM")
REQUESTS = ("101", "102", "103", "105", "106", "107", "108", "109", "110")
FILES = (
    "utils/experiment/recognition_comparison.py",
    "utils/experiment/predict/sor_writeback.py",
    "utils/experiment/predict/recognition_comparison.py",
    "utils/experiment/predict/recognition_paths.py",
    "utils/experiment/recognition_execution.py",
)


# 盲端只读实现源码。抽样配置的内容由准备端校验，盲端使用既定摘要。
BASE_SOURCES = (
    "utils/readers/anatomy.py",
    *(
        f"utils/experiment/inputs/{name}.py"
        for name in (
            "recognition_windows",
            "recognition_cases",
            "streams",
            "manifests",
            "missing",
            "selection",
            "population",
            "offset",
            "directions",
            "direction_records",
            "offset_inputs",
        )
    ),
)
EXTRA_SOURCES = tuple(
    f"utils/experiment/inputs/{name}.py"
    for name in ("recognition_comparison", "recognition_c14", "whole_window")
)


def generators(*, legacy=False):
    v = version(*BASE_SOURCES)
    v["files"][spec.PROFILE] = spec.PROFILE_SHA
    original = fp(v)
    extra = version(*EXTRA_SOURCES)
    if legacy:
        # a9e326c 按 109 单独判断 C14，现版还允许表 62 独立请求。
        extra["files"]["utils/experiment/inputs/recognition_comparison.py"] = (
            "8e70ec41b68f6f54c0fc399dde8ec6504aa55ddd1b95048f01da448ba81e7371"
        )
    return original, fp([original, extra])


def check_generators(grant, *, legacy=False):
    original, extended = generators(legacy=legacy)
    if grant["schema"] == spec.SCHEMA:
        need(grant["generator"] == original, "Different 59(a) source generator")
    else:
        need(
            grant["base_generator"] == original and grant["generator"] == extended,
            "Different comparison generator",
        )


def pieces(request):
    need(
        type(request) is list and request and set(request) <= set(REQUESTS),
        "Unknown or empty comparison request",
    )
    groups = []
    cfg = rc.config()
    if "101" in request:
        groups.append("59a")
    if "102" in request:
        groups.extend(["C0/Naive-Rep", "C0/AT-SR"])
        groups.extend(f"59b/{c}/{m}" for c, m in cfg["table59b"] if m in CONTROLS)
    if "103" in request:
        for c in ("C1", "C2"):
            groups.extend([f"{c}/Mask-Only", f"59b/{c}/Mask-Only"])
    if "105" in request:
        groups.append("4.4")
    if "106" in request:
        groups.extend(["59a/C5", "59a/C6"])
    if "108" in request:
        groups.append("18b")
    if "107" in request:
        groups.extend(f"62/{c}/{m}" for m in ("ITRC", "SCG") for c in cfg["table61"][m])
    if "109" in request:
        groups.append("62/C14/RMFM")
    if "110" in request:
        groups.append("62")
    return rc.expand(groups)


def conditions(plan):
    active = {p["condition"] for p in plan.values()}
    return [c for c in spec.conditions(None) if c in active] or ["C0"]


def jobs(plan, windows):
    out = {}
    for name, p in plan.items():
        rows = windows[spec.window_name(p["condition"], p["draw"])]
        out[fp(name)] = dict(
            method=p["method"],
            inputs=[r["sample"] for r in rows],
            source=fp(rows),
            basis=fp([spec.SCHEMA, rows[0].get("weight_sha256")]),
        )
    return out


def validate(grant, ticket):
    need(
        set(grant)
        == {
            "schema",
            "ticket_sha256",
            "binding_sha256",
            "admission_sha256",
            "generator",
            "base_generator",
        }
        and grant["schema"] == SCHEMA
        and grant["ticket_sha256"] == sha256(wire(ticket)).hexdigest(),
        "Invalid comparison grant",
    )
    for field in ("binding_sha256", "admission_sha256", "generator", "base_generator"):
        key(grant[field])
    need(
        set(ticket)
        == {"schema", "mode", "members", "assignment", "model", "jobs", "windows"}
        and ticket["schema"] == SCHEMA
        and ticket["mode"] == "synthetic-Verify"
        and fp(spec.schedule()) == fp({k: ticket[k] for k in ("members", "assignment")})
        and set(ticket["model"]) == {"parameters", "buffers"}
        and all(key(v) for v in ticket["model"].values()),
        "Invalid ordered Verify ticket",
    )
    rows = ticket["jobs"]
    declared = pieces(list(REQUESTS))
    # 从可见方法反推完整请求，拒绝缺项、附带任务和额外观测。
    requests = [q for q in REQUESTS if all(fp(n) in rows for n in pieces([q]))]
    need(rows.keys() == {fp(n) for n in pieces(requests)}, "Incomplete job scope")
    sources: dict = {}
    used: set[str] = set()
    for n, p in declared.items():
        if fp(n) not in rows:
            continue
        r = rows[fp(n)]
        need(
            set(r) == {"method", "inputs", "source", "basis"}
            and r["method"] == p["method"]
            and type(r["inputs"]) is list
            and len(r["inputs"]) == spec.TEMPLATES
            and key(r["source"])
            and key(r["basis"])
            and (r["basis"] == fp([spec.SCHEMA, None]))
            == (p["condition"] not in spec.WEIGHTED),
            "Invalid job",
        )
        used.update(key(s) for s in r["inputs"])
        ref = r["inputs"], r["source"], r["basis"]
        need(
            sources.setdefault((p["condition"], p["draw"]), ref) == ref,
            "Different observations",
        )
    need(
        ticket["windows"].keys() == used
        and all(key(s) for s in ticket["windows"].values()),
        "Unexpected observations",
    )


def implementation():
    return dict(spec.implementation(), comparison=version(*FILES))


def header(doc, impl, grant_sha256=None, *, read_only=False):
    check_generators(doc["grant"], legacy=read_only and "execution" not in doc)
    if "execution" in doc:
        doc = execution.check(doc)
    else:
        # 仅对 a9e326c 的已签封版本开放普通复评。其余依赖仍逐项与当前实现核对。
        need(read_only, "Legacy seal lacks an execution identity")
        files = dict(impl["comparison"]["files"])
        del files["utils/experiment/recognition_execution.py"]
        files["utils/experiment/recognition_comparison.py"] = (
            "d78a03ff67413cd71b578ef8e58df12c96ab74787615a6709aba0cd651f04e5a"
        )
        files["utils/experiment/predict/recognition_comparison.py"] = (
            "dd6e30e77e2e32b17039b7d25d762cb2858a142b50a93ad9bcf7e9cdf57d51ef"
        )
        impl = dict(impl, comparison=dict(impl["comparison"], files=files))
    tasks = ev.header(doc, impl, grant_sha256, validate=validate, order=ORDER)
    size = impl["network"]["batch_size"]
    expected: list[list[str]] = []
    for method in ORDER:
        keys = [k for k in doc["computed"] if tasks[k][0] == method]
        expected.extend(keys[i : i + size] for i in range(0, len(keys), size))
    need(
        [b["keys"] for b in doc["batches"]] == expected, "Different invocation batches"
    )
    return tasks
