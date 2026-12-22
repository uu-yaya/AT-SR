"""逐项重放之后的交叉核查。不同来源只列各自范围，绝不把空交集记作相符。"""

from collections import Counter
import numpy as np
from utils.io import need, read
from .inputs.build import fingerprint as fp

D5 = "interpolation-errors"
WB = "writeback-effect"
MATCH = "equal-budget"
MEMBER = (
    "condition",
    "draw",
    "video",
    "anchor",
    "seed",
    "source_id",
    "input_id",
    "truth_id",
    "token",
)
P6 = (
    "recognition-main",
    "confusion-c5",
    "prediction-states",
    "repair-predictions",
    "endpoint-predictions",
    "module-scope",
    "recognition-controls",
    "recognition-ablation",
    "missing-examples",
)


def distinct(reason, **scope):
    return dict(status="different_sources", paired=False, reason=reason, **scope)


def same(a, b, fields, label):
    for field in fields:
        need(fp(a[field]) == fp(b[field]), f"{label}/{field} 不一致")


def batch(data):
    row = data["source"]["source"]["batch"]
    return [row["id"], row["sha256"]]


def candidates(d5, wb):
    if batch(d5) != batch(wb):
        return distinct("D5 与完整写回的输入批次不同", candidate=batch(d5), writeback=batch(wb))
    members = {c["token"]: c for c in wb["clips"] if c["condition"] in ("C4", "C5", "C6")}
    keys = []
    valid = 0
    sealed = d5["level"] == wb["level"] == "sealed"
    for clip in d5["clips"]:
        ref = clip["member"]
        token = ref["token"]
        other = members.pop(token)
        same(ref, other, MEMBER, token)
        points = {tuple(p["key"]): p for p in other["points"]}
        if sealed:
            coords = {tuple(x["key"]): x for x in wb["inspected"][token]["points"]}
            source = {tuple(x["key"][2:]): x for x in d5["inspected"][token]}
        for row in clip["points"]:
            loc = tuple(row["key"][2:])
            q = points.pop(loc)
            label = f"{token}/{loc}"
            need(
                row["key"][:2] == [ref["video"], ref["anchor"]]
                and q["scale"] == row["scale"]
                and row["errors"]["O-FB"] == q["all_error"],
                label + " 候选写回误差或尺度不同",
            )
            if "alarm_index" in row:
                need(
                    row["alarm_index"] == q["alarm_index"] and q["gain"] is not None,
                    label + " 报警行不符",
                )
                valid += 1
                if sealed:
                    need(
                        coords[loc]["all"] == source.pop(loc)["xy"]["O-FB"], label + " 封存坐标不同"
                    )
            else:
                need(
                    q["gain"] is None and q["all_error"] == q["input_error"],
                    label + " 非候选改变了误差",
                )
            keys.append([token, *loc, q["alarm_index"]])
        need(not points and (not sealed or not source), token + " 有未对齐位置")
    need(not members, "D5 缺写回成员")
    return dict(
        status="checked" if keys else "empty",
        batch=batch(wb),
        clips=len(d5["clips"]),
        points=len(keys),
        candidates=valid,
        remaining=len(keys) - valid,
        keys_sha256=fp(keys),
        coordinate_checks=valid if sealed else None,
        conditions=["C4", "C5", "C6"],
    )


def selection(wb, matched):
    if batch(wb) != batch(matched):
        return distinct("完整写回与等量写回的输入批次不同")
    same(wb["source"], matched["source"]["writeback"], ("seals",), "写回父封存")
    count = 0
    for a, b in zip(wb["clips"], matched["clips"], strict=True):
        same(a, b, (*MEMBER, "position", "full_id", "group", "untouched"), a["token"])
        need(a["pad_sha256"] == b["sha256"], a["token"] + " PAD 成员被替换")
        for p, q in zip(a["points"], b["offsets"], strict=True):
            same(p, q, p.keys(), a["token"] + str(p["key"]))
            count += 1
    for a, b in zip(wb["rounds"], matched["rounds"], strict=True):
        same(
            a, b, ("group", "draw", "condition", "N", "K", "M", "offsets", "untouched"), a["group"]
        )
        for k in ("all", "full"):
            left = a[k]
            right = b[k] if k == "all" else b["methods"][k]
            same(left, right, ("accepted", "error_sum", "nmeoff"), a["group"] + k)
            need(
                left["modified"] == right["untouched_modified"], a["group"] + " 未扰动点修改数不符"
            )
    return dict(status="checked", members=len(wb["clips"]), points=count, rounds=len(wb["rounds"]))


def matrix(*records):
    pieces = {}
    cases = {}
    ref = records[0]
    overlap = 0
    for i, record in enumerate(records):
        panels = record.values() if "19b" in record else (record,)
        for data in panels:
            if ref["source"]["seal_sha256"] != data["source"]["seal_sha256"]:
                return distinct("识别条目未共用封存", record=i)
            same(ref, data, ("roster", "labels", "assignment"), "识别登记")
            if P6[i] != "repair-predictions" or "members" in data:
                same(ref, data, ("members",), "识别成员序号")
            for name, ids in data["pieces"].items():
                if name in pieces:
                    overlap += 1
                need(pieces.setdefault(name, ids) == ids, "识别分组错位 " + name)
            for uid, c in data["cases"].items():
                need(cases.setdefault(uid, c) == c, "识别分数或成员不同 " + uid)
    return dict(
        status="checked" if overlap else "empty",
        members=len(ref["roster"]),
        pieces=len(pieces),
        shared_occurrences=overlap,
        cases=len(cases),
        roster_sha256=fp(ref["roster"]),
    )


def point_scope(points):
    """同源核对。按片段、原位置去重，区分人工缺失和全体缺失。"""
    keys = set()
    clips = set()
    counts = Counter()
    for p in points:
        uid = (p["clip"], *p["key"])
        need(uid not in keys, f"缺失点重复 {uid}")
        keys.add(uid)
        written = p["written"]
        used = written and any(p["moved"])
        changed = written and np.linalg.norm(np.subtract(p["B"], p["A"])) > 1e-6
        need(p["changed"] == changed and (not changed or used), f"填补改变位置不符 {uid}")
        if changed:
            clips.add(p["clip"])
        counts["native" if p["native"] else "artificial"] += 1
        counts["all_used"] += int(used)
        counts["all_changed"] += int(changed)
        counts["cancelled"] += int(used and sum(p["moved"]) == 2 and not changed)
        if not p["native"]:
            counts["artificial_used"] += int(used)
            counts["artificial_changed"] += int(changed)
            counts["evaluable"] += int(written and p["scales_valid"])
    return dict(counts, changed_clip_occurrences=len(clips))


def component_scope(rows):
    """同源标量可评价性与实际入网变化分开。"""
    seen = set()
    counts = Counter()
    for r in rows:
        ident = (r["clip"], *r["key"])
        need(ident not in seen, f"标量重复 {ident}")
        seen.add(ident)
        pre, post = r["pre"], r["post"]
        a, b = float(np.float32(pre)), float(np.float32(post))
        need(
            all(np.isfinite(x) for x in (pre, post, a, b))
            and ("input" not in r or r["input"] == [a, b]),
            f"入网精度错位 {ident}",
        )
        built = abs(pre - post) > 1e-6
        network = abs(a - b) > 1e-6
        need((not built and not network) or r["dependent"], f"无依赖却变化 {ident}")
        counts["input_pairs_checked"] += int("input" in r)
        counts["dependent"] += int(r["dependent"])
        counts["eligible"] += int(r["dependent"] and r["reference_valid"])
        counts["float64_changed"] += int(built)
        counts["float32_changed"] += int(network)
    return dict(counts)


def split(left, right, reason, **evidence):
    a = sorted({(m["video"], m["anchor"]) for m in left["members"]})
    b = sorted({tuple(r[1:]) for r in right["roster"]})
    # P6 底层复用模板，剪辑号巧合也不能替代 P4 成员的完整来源标识。
    return distinct(
        reason,
        p4_members=len(a),
        p6_members=len(b),
        p4_roster_sha256=fp(a),
        p6_roster_sha256=fp(b),
        coincident_video_anchor=len(set(a) & set(b)),
        **evidence,
    )


def endpoints(d11, fig18):
    rows = [m for m in d11["members"] if m["condition"] in ("C5", "C6")]
    points = [
        dict(
            p,
            clip=m["token"],
            key=[p["slot"], p["joint"], p["t"]],
            native=False,
            scales_valid=p["exclusion"] is None,
        )
        for m in rows
        for p in m["points"]
    ]
    right = [r["figure18a"] for c in ("C5", "C6") for r in fig18["rows"][c]["rounds"]]
    values = {
        k: sum(r["counts"][k] for r in right)
        for k in ("missing", "used", "changed", "native", "cancelled")
    }
    values["changed_clip_occurrences"] = sum(len(set(r["members"]["changed"])) for r in right)
    return split(
        d11,
        fig18,
        "D11 为人工缺失，图 18 还含原生缺失，P6 模板没有共同的 P4 片段身份",
        d11=point_scope(points),
        figure18=values,
    )


def precision(d14, fig19):
    panel = fig19["19b"]
    counts = sum(
        g["count"] for r in d14["rounds"] if r["condition"] == "C14" for g in r["groups"].values()
    )
    comps = panel["selected"]["components"] if panel["selected"] else []
    parts = component_scope(
        [
            dict(
                clip=0,
                key=c["index"],
                pre=c["pre"],
                post=c["post"],
                dependent=c["masked"],
                reference_valid=True,
            )
            for c in comps
        ]
    )
    return split(
        d14,
        panel,
        "D14 是全体可评价标量的构建态误差，图 19b 是同点案例，P6 模板名册独立",
        d14_eligible=counts,
        figure19b_selected_conversions=parts,
        figure19b_actual_input="checked by item using archived float32 arrays",
        error_precision="float64",
        network_precision="float32",
    )


def crosschecks(out, rows):
    tasks = {
        "D5-writeback": (candidates, [D5, WB]),
        "writeback-selection": (selection, [WB, MATCH]),
        "P6-pieces": (matrix, P6),
        "D11-figure18": (endpoints, ["fill-overall", "endpoint-predictions"]),
        "D14-figure19": (precision, ["residual-error", "missing-examples"]),
    }
    results = {}
    for name, (check, deps) in tasks.items():
        missing = [uid for uid in deps if rows[uid]["status"] not in ("exported", "omitted")]
        if missing:
            results[name] = dict(status="not_run", blocked=missing)
            continue
        try:
            result = check(*(read(out / "items" / uid / uid / "detail.json") for uid in deps))
        except (
            OSError,
            KeyError,
            IndexError,
            ValueError,
            TypeError,
            AttributeError,
            OverflowError,
        ) as exc:
            result = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
        results[name] = dict(result, items=list(deps))
    return results
