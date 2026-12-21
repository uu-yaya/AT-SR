"""验证基线与测试计划。条件、登记人数及输入版本均来自 P0。"""

from utils.io import need
from utils.readers.registry import audit_factory
from ..pad_contract import ROOT
from .batch import matrix_config, scope

PLAN = "atsr.pad.plan.v1"
BASELINE = "atsr.pad.baseline.v1"
TEST = ("1.2", "1.3B", "1.4A", "1.4B")


def plan(spec):
    need(
        set(spec) == {"mode", "adapter", "schema"} and spec["mode"] == "Verify",
        "Invalid PAD plan",
    )
    matrix = matrix_config(ROOT, audit_factory(spec["adapter"]))

    def group(split, *names):
        return scope(split, list(names), matrix["target"][split], matrix)

    plans = {name: group("test", name) for name in TEST}
    plans["1.3A"] = group("validation", "1.3A")
    plans["1.4"] = group("test", "1.4A", "1.4B")
    plans["test"] = group("test", *TEST)
    previous = set(matrix["test"]["1.1"])
    shared = [f"C{i}" for i in matrix["validation"]["1.3A"] if i in previous]
    return dict(
        plans=plans,
        p1_overlap=group("validation", *shared)["expected_records"],
        formal=False,
        detection=False,
    )


def validate(spec):
    if spec["schema"] != BASELINE:
        return
    split = spec["split"]
    need(
        (split == "validation" and spec["purpose"] == "1.3A")
        or (split == "test" and spec["purpose"] in TEST),
        "Invalid baseline purpose or split",
    )
    if "draws" in spec:
        ds = spec["draws"]
        need(
            isinstance(ds, list)
            and ds
            and all(type(d) is int and 1 <= d <= 3 for d in ds)
            and len(ds) == len(set(ds))
            and set(spec["conditions"]) != {"C0"},
            "Invalid baseline draws",
        )


def restrict(spec, matrix, registered):
    if spec["schema"] == BASELINE:
        allowed = scope(spec["split"], [spec["purpose"]], 0, matrix)["conditions"]
    else:
        allowed = [f"C{i}" for i in matrix["test"]["1.1"]]
    need(
        set(spec["conditions"]) <= set(allowed) & set(registered),
        "Unexpected or unregistered PAD condition",
    )


def selected(spec, versions):
    if "draws" not in spec:
        return versions
    return [(c, d) for c, d in versions if d is None or d in spec["draws"]]


def offsets(rows):
    """只入评分侧记录。位置、方向与输入文件的登记身份分别保留。"""
    return [
        {
            k: row[k]
            for k in (
                "condition",
                "draw",
                "seed",
                "input_id",
                "off_id",
                "direction_id",
                "observable_id",
                "truth_id",
            )
        }
        for row in rows
        if row["condition"] != "C0"
    ]
