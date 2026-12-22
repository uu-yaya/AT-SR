"""P7 第 4.3.1 节。只读独立锁定的 P4 合成评分回执，从逐点记录重建三张表。"""

from collections import defaultdict
from math import fsum, isfinite
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from utils.io import need, sha
from ..inputs.build import fingerprint as fp
from ..pad_contract import key
from .presentation_archive import document

TABLES = {"fill-overall": "D11", "fill-modified": "D11", "offset-endpoints": "D12"}
JOINT = "atsr.presentation.ofmr.join.v1"
ORDER = {"D11": ("C1", "C2", "C7", "C5", "C6"), "D12": ("C7", "C5", "C6")}
CLASSES = ("lower", "same", "higher")
DRAWS = (1, 2, 3)
EPS_PX, EPS_ERROR = 1e-6, 1e-6
# P4 #84 的评分、复核及上游版本。与独立回执摘要分别校验。
VERSIONS = {
    "D11": "05643a1b6ea54503dc17eb3ba5adc080ec797429de3296cb8b9a12639990dfaf",
    "D12": "78add68de0eb36e9298c033096dfffee4f48545d95086737d29d7594289ef32a",
}
FIELDS = {
    "D11": ("verifier", "review", "checks", "version"),
    "D12": ("verifier", "windows", "aggregate", "projection", "pad_index", "pad_mask"),
}


def _same(actual, expected, where):
    need(fp(actual) == fp(expected), f"{where} 与复算不符")


def _int(i):
    return type(i) is int and i >= 0


def _number(x):
    return type(x) in (int, float) and isfinite(x)


def _xy(value, where):
    need(
        type(value) is list and len(value) == 2 and all(map(_number, value)),
        f"{where} 坐标无效",
    )
    return np.asarray(value, dtype=np.float64)


def _gap(t, sides, where):
    need(
        type(sides) is list and len(sides) == 2 and all(type(s) is int for s in sides),
        f"{where} 端点无效",
    )
    a, b = sides
    need(-1 <= a < t and (b == -1 or t < b < 20), f"{where} 左右端点错位")
    if a >= 0 and b >= 0:
        right = (t - a) / (b - a)
        return [1.0 - right, right]
    return [float(a >= 0), float(b >= 0)]


def _locations(rows, anchor, field, where, *, temporal=True):
    """P4 Volleyball 合成窗口。点在记录内按原始窗口帧、槽位、关节排序。"""
    need(type(rows) is list, f"{where} 缺逐点数组")
    ids, positions = [], []
    for p in rows:
        t, slot, joint = p["t"], p["slot"], p["joint"]
        need(
            all(map(_int, (t, slot, joint, p[field], p["frame"])))
            and t < 20
            and slot < 12
            and joint < 17
            and p["frame"] == anchor - 10 + t,
            f"{where} 帧或关节错位 {p[field]}",
        )
        ids.append(p[field])
        positions.append((t, slot, joint))
    need(
        ids == sorted(set(ids)) and len(set(positions)) == len(positions),
        f"{where} 索引或位置重复、乱序",
    )
    if temporal:
        need(positions == sorted(positions), f"{where} 位置顺序不符")
    return positions


def fill_point(p, where):
    """一条记录中的 written 是 P4 已比对两方案掩码后的共用标记。"""
    where = f"{where} 点 {p['index']}"
    written = p["written"]
    need(
        type(written) is bool
        and all((p[k] is not None) == written for k in ("A", "B")),
        f"{where} A、B 填补状态不同",
    )
    weights = _gap(p["t"], p["endpoints"], where)
    _same(p["weights"], weights, where + " 权重")
    moved = p["moved"]
    need(
        type(moved) is list
        and len(moved) == 2
        and all(
            type(v) is bool and (not v or s >= 0) for v, s in zip(moved, p["endpoints"])
        ),
        f"{where} 修改标记异常",
    )
    need(not written or any(weights), f"{where} 无端点却填补")
    ref = _xy(p["reference"], where)
    sa, sb = p["scale_a"], p["scale_b"]
    need(
        all(x is None or (_number(x) and x > 0) for x in (sa, sb)),
        f"{where} 参考尺度无效",
    )
    need(sa == sb and p["conflict"] is False, f"{where} 两侧参考尺度不同或单侧无效")
    a = b = delta = category = None
    changed = False
    modified = written and any(moved)
    if written:
        xa, xb = (_xy(p[k], where) for k in ("A", "B"))
        changed = bool(np.linalg.norm(xb - xa) > EPS_PX)
        need(not changed or modified, f"{where} 未用修改端点却发生位移")
        if sa is not None:
            a = float(np.linalg.norm(xa - ref) / sa)
            b = float(np.linalg.norm(xb - ref) / sb)
            delta = b - a
            need(isfinite(delta), f"{where} 非有限误差")
            if modified:
                category = (
                    "lower"
                    if delta < -EPS_ERROR
                    else "higher"
                    if delta > EPS_ERROR
                    else "same"
                )
    derived = dict(
        modified=modified,
        changed=changed,
        error_a=a,
        error_b=b,
        delta=delta,
        category=category,
    )
    for k, v in derived.items():
        _same(p[k], v, f"{where} {k}")
    reason = "not_filled" if not written else "invalid_scale" if sa is None else None
    return dict(
        p,
        **derived,
        exclusion=reason,
        local_exclusion=reason
        if modified
        else "no_modified_endpoint"
        if written
        else "not_filled",
    )


def fill_round(items):
    common = [p for p in items if p["written"]]
    local = [p for p in common if p["modified"]]
    result = dict(
        missing=len(items),
        modified=len(local),
        changed=sum(p["changed"] for p in common),
        share=len(local) / len(common) if common else None,
        blocked=False,
    )
    for name, rows, field, metric in (
        ("A", common, "error_a", "nme_a"),
        ("B", common, "error_b", "nme_b"),
        ("common", common, "delta", "delta"),
        ("local", local, "delta", "local_delta"),
    ):
        values = [p[field] for p in rows if p[field] is not None]
        result[name] = len(rows)
        result[name + "_valid"] = len(values)
        result[name + "_invalid"] = len(rows) - len(values)
        result[metric] = fsum(values) / len(values) if values else None
    counts = {c: sum(p["category"] == c for p in local) for c in CLASSES}
    n = result["local_valid"]
    need(sum(counts.values()) == n, "误差变化三类合计不符")
    result.update(
        classes=counts, proportions={c: v / n if n else None for c, v in counts.items()}
    )
    result["undefined"] = {
        k: "empty_denominator" for k, v in result.items() if v is None
    }
    return result


def _stats(rows, field, *, signs=False):
    values = {r["draw"]: r[field] for r in rows if r[field] is not None}
    v = list(values.values())
    result = dict(
        n=len(v),
        draws=list(values),
        mean=mean(v) if v else None,
        sd=stdev(v) if len(v) > 1 else None,
        status="multiple" if len(v) > 1 else "single" if v else "undefined",
    )
    if signs:
        result.update(
            negative=sum(x < 0 for x in v),
            positive=sum(x > 0 for x in v),
            equal=v.count(0),
        )
    return result


def fill_summary(condition, rows):
    result = dict(blocked=False, share=_stats(rows, "share"))
    for k in ("missing", "A", "B", "common", "modified", "changed", "local"):
        suffixes = (
            ["", "_valid", "_invalid"] if k in ("A", "B", "common", "local") else [""]
        )
        for s in suffixes:
            result[k + s] = sum(r[k + s] for r in rows)
    for k in ("nme_a", "nme_b", "delta", "local_delta"):
        result[k] = _stats(rows, k, signs=True)
    result["classes"] = {c: sum(r["classes"][c] for r in rows) for c in CLASSES}
    need(
        sum(result["classes"].values()) == result["local_valid"],
        f"{condition} 三类合计错误",
    )
    result["proportions"] = {
        c: _stats([dict(r["proportions"], draw=r["draw"]) for r in rows], c)
        for c in CLASSES
    }
    trend = None
    if condition in ORDER["D12"]:
        d = result["delta"]["mean"]
        trend = (
            "undefined"
            if d is None
            else "lower"
            if d < 0
            else "higher"
            if d > 0
            else "equal"
        )
    return dict(result, H8=trend)


def _endpoint(e, links, where):
    where = f"{where} 端点 {e['index']}"
    need(links, f"{where} 不关联人工缺失点")
    _same(e["links"], links, where + " 关联")
    scale = e["scale"]
    need(_number(scale) and scale >= 5, f"{where} 偏移尺度无效")
    ref, x, y = (_xy(e[k], where) for k in ("reference", "xin", "xoff"))
    changed = bool(np.linalg.norm(y - x) > EPS_PX)
    detected, accepted = e["detected"], e["accepted"]
    need(
        type(detected) is bool
        and type(accepted) is bool
        and (not changed or accepted)
        and (not accepted or detected)
        and (accepted or np.array_equal(x, y)),
        f"{where} 检出、接受、实际修改不符",
    )
    state = "modified" if changed else "detected_unchanged" if detected else "missed"
    derived = dict(
        changed=changed,
        state=state,
        input_error=float(np.linalg.norm(x - ref) / scale),
        output_error=float(np.linalg.norm(y - ref) / scale),
    )
    for k, v in derived.items():
        _same(e[k], v, f"{where} {k}")
    return dict(e, **derived)


def endpoint_clip(m, where, paired=None):
    gaps, ends = m["missing"], m["endpoints"]
    absent = set(_locations(gaps, m["anchor"], "gap_index", where))
    poses = _locations(ends, m["anchor"], "index", where, temporal=False)
    need(absent.isdisjoint(poses), f"{where} 人工偏移端点也是缺失点")
    changed = {e["index"]: e["changed"] for e in ends}
    lookup = dict(zip(poses, (e["index"] for e in ends), strict=True))
    links = defaultdict(list)
    missing = []
    if paired is not None:
        need(len(gaps) == len(paired["points"]), f"{where} 两份回执缺失点数不符")
    for i, g in enumerate(gaps):
        sides = [g["left"], g["right"]]
        _gap(g["t"], sides, where)
        need(
            all((s, g["slot"], g["joint"]) not in absent for s in sides),
            f"{where} 缺失点 {i} 以缺失位置作端点",
        )
        keys = [lookup.get((s, g["slot"], g["joint"])) for s in sides]
        used = [k for k in keys if k is not None]
        _same(g["offset_indices"], used, f"{where} 缺失点 {i} 关联端点")
        for k in used:
            links[k].append(i)
        written = None
        if paired is not None:
            p = paired["points"][i]
            need(
                p["index"] == g["gap_index"]
                and sides == p["endpoints"]
                and all(g[k] == p[k] for k in ("t", "slot", "joint", "frame")),
                f"{where} 缺失点 {i} 位置串换",
            )
            written = p["written"]
            for k, moved in zip(keys, p["moved"], strict=True):
                if k is not None:
                    need(
                        moved == changed[k],
                        f"{where} 端点 {k} 修改不符",
                    )
        missing.append(dict(g, associated=bool(used), written=written))
    checked = [_endpoint(e, links[e["index"]], where) for e in ends]
    comparison = None
    pad = m["pad_endpoints"]
    if m["condition"] == "C7":
        need(pad == [], f"{where} C7 不含实验 1.4 端点对照")
    else:
        pad_map = {p["index"]: p for p in pad}
        need(
            len(pad_map) == len(pad) and all(map(_int, pad_map)),
            f"{where} 临时填补端点重复",
        )
        ref, observed = set(links), set(pad_map)
        for e in checked:
            if e["index"] in observed:
                q = pad_map[e["index"]]
                need(
                    all(e[k] == q[k] for k in ("slot", "joint", "frame"))
                    and type(q["used_by_frames"]) is list
                    and all(
                        gaps[i]["frame"] in q["used_by_frames"] for i in e["links"]
                    ),
                    f"{where} 跨实验端点错位",
                )
        comparison = dict(
            shared=sorted(ref & observed),
            d12_only=sorted(ref - observed),
            pad_only=sorted(observed - ref),
            d12_n=len(ref),
            pad_n=len(observed),
        )
    _same(m["comparison"], comparison, where + " 对照集合")
    return dict(m, missing=missing, endpoints=checked, comparison=comparison)


def endpoint_round(members):
    points = [e for m in members for e in m["endpoints"]]
    gaps = [g for m in members for g in m["missing"] if g["associated"]]
    n = len(points)
    detected = sum(p["detected"] for p in points)
    modified = sum(p["changed"] for p in points)
    a, b = (fsum(p[k] for p in points) for k in ("input_error", "output_error"))
    result = dict(
        n=n,
        associated=len(gaps),
        detected=detected,
        modified=modified,
        missed=n - detected,
        detected_unchanged=detected - modified,
        input_sum=a,
        output_sum=b,
        detection_rate=detected / n if n else None,
        modification_rate=modified / n if n else None,
        input_nme=a / n if n else None,
        output_nme=b / n if n else None,
        undefined=None if n else "no_artificial_offset_endpoint",
    )
    if members[0]["condition"] != "C7":
        result["comparison"] = {
            k: sum(len(m["comparison"][k]) for m in members)
            for k in ("shared", "pad_only", "d12_only")
        }
        result["comparison"].update(
            d12_n=n, pad_n=sum(len(m["pad_endpoints"]) for m in members)
        )
    return result


def endpoint_summary(condition, rows):
    counts = ("n", "associated", "detected", "modified", "missed", "detected_unchanged")
    rates = ("detection_rate", "modification_rate", "input_nme", "output_nme")
    return dict(
        condition=condition,
        rounds=rows,
        **{k: sum(r[k] for r in rows) for k in counts},
        **{k: _stats(rows, k) for k in rates},
    )


def _identity(doc, kind):
    need(
        type(doc) is dict
        and doc["entry"] == "atsr-score"
        and doc["schema"] == f"atsr.ofmr.{kind}.v1"
        and doc["scope"] == "synthetic-Verify"
        and doc["mode"] == "Verify"
        and doc["formal"] is False
        and doc.get("formal_eligible", False) is False
        and doc["ok"] is True,
        f"{kind} 仅接受成功的 P4 合成 Verify 回执",
    )
    command = doc["command"]
    flag = "--score-recovery" if kind == "D11" else "--score-ofmr"
    need(
        type(command) is list
        and command[:2] == ["atsr-score", flag]
        and command.count("--" + kind.lower()) == 1,
        f"{kind} 入口不符",
    )
    upstream = doc["upstream"]
    versions = {k: doc[k] for k in FIELDS[kind]} | {"upstream": upstream["version"]}
    need(fp(versions) == VERSIONS[kind], f"{kind} 评分版本不符")
    for d, fields in (
        (doc["batch"], ("id", "sha256")),
        (upstream, ("prepared_sha256", "seal")),
    ):
        for k in fields:
            key(d[k])
    if kind == "D11":
        need(
            doc["experiment"] == "3.1"
            and doc["conflicts"] == []
            and doc["plan"]["mode"] == "Verify"
            and doc["plan"]["formal"] is False
            and doc["plan"]["split"] == "test"
            and "3.1" in doc["plan"]["experiments"]
            and doc["plan"]["matrix"]
            == "d3e30b6ca93040f7aa83c37fc4df7b4698a7b5226e9d45fc447b2318996d9039"
            and doc["sealed"] == upstream["expected"]
            and doc["seals"].keys() == {"M-A", "M-B"},
            "D11 来源、冲突或方案不符",
        )
        requests = [
            q for q in doc["plan"]["requests"] if q["condition"] in ORDER["D11"]
        ]
        _same(
            requests,
            [dict(condition=c, draw=d) for c in sorted(ORDER["D11"]) for d in DRAWS],
            "D11 轮次计划",
        )
        key(doc["prepared_sha256"])
        for name, n in (("M-A", doc["actual"]), ("M-B", doc["sealed"])):
            key(doc["seals"][name]["seal"])
            need(
                doc["seals"][name]["members"] == n
                and Path(doc["seals"][name]["run"]).name == name,
                f"D11 {name} 方案或封存数量不符",
            )
    members = doc["members"]
    need(
        type(members) is list
        and members
        and _int(doc["actual"])
        and _int(doc["expected"])
        and len(members) == doc["actual"] == doc["expected"] <= upstream["expected"],
        f"{kind} 成员数量不符",
    )
    roster = sorted({(m["video"], m["anchor"]) for m in members})
    expected = [
        (i, v, a, c, d)
        for i, (v, a) in enumerate(roster)
        for c in sorted(ORDER[kind])
        for d in DRAWS
    ]
    need(len(expected) == len(members), f"{kind} 缺少条件、轮次或片段")
    sources = {}
    groups = {}
    for m, (i, v, a, c, d) in zip(members, expected, strict=True):
        where = f"{kind}/{c}/{d}/{v}-{a}"
        _same(
            [m[k] for k in ("position", "video", "anchor", "condition", "draw")],
            [i, v, a, c, d],
            where + " 成员顺序",
        )
        need(
            _int(v)
            and _int(a)
            and m["split"] == "test"
            and m["sample"] == f"{v}-{a}"
            and _int(m["seed"])
            and m["seed"] == (36, 4, 5)[d - 1],
            f"{where} 划分或种子不符",
        )
        for field in ("source_id", "input_id", "observable_id", "truth_id", "group"):
            key(m[field])
        _same(
            m["source_id"], sources.setdefault(i, m["source_id"]), where + " 原始片段"
        )
        _same(m["group"], groups.setdefault((c, d), m["group"]), where + " 轮次归属")
        token = fp([["test", v, a, c, d], m["input_id"], m["observable_id"]])
        need(m["token"] == token, f"{where} 成员键不符")
        if kind == "D11":
            for field in ("window_id", "sha256", "miss_id"):
                key(m[field])
            need(m["methods"].keys() == {"M-A", "M-B"}, f"{where} 填补方案不齐")
            for method in m["methods"].values():
                key(method["result"])
                key(method["result_id"])
        else:
            key(m["result_id"])
    need(
        len(set(groups.values())) == len(groups)
        and len(set(sources.values())) == len(roster),
        f"{kind} 轮次或片段身份重复",
    )
    return roster


def linked_recovery(c, d, clips, values, paired):
    gaps = [g for m in clips for g in m["missing"] if g["associated"]]
    return dict(
        condition=c,
        draw=d,
        associated=len(gaps),
        missed=values["missed"],
        detected_unchanged=values["detected_unchanged"],
        unmodified=values["n"] - values["modified"],
        not_recovered=sum(not g["written"] for g in gaps) if paired else None,
        reason=None if paired else "D12 has no final fill mask",
    )


def _replay(doc, kind, paired=None):
    roster = _identity(doc, kind)
    members = []
    by_draw = defaultdict(list)
    for m in doc["members"]:
        c, d = m["condition"], m["draw"]
        where = f"{kind}/{c}/{d}/{m['sample']}"
        if kind == "D11":
            absent = set(_locations(m["points"], m["anchor"], "index", where))
            row = dict(m, points=[fill_point(p, where) for p in m["points"]])
            changes = {}
            for p in row["points"]:
                for t, moved in zip(p["endpoints"], p["moved"], strict=True):
                    if t >= 0:
                        loc = t, p["slot"], p["joint"]
                        need(
                            loc not in absent
                            and changes.setdefault(loc, moved) == moved,
                            f"{where} 点 {p['index']} 端点身份或修改状态矛盾",
                        )
        else:
            other = None
            if paired is not None:
                need(m["token"] in paired, f"{where} 配对回执缺少片段")
                other = paired[m["token"]]
                for k in (
                    "source_id",
                    "truth_id",
                    "group",
                    "position",
                    "sample",
                    "seed",
                ):
                    _same(m[k], other[k], where + " 配对 " + k)
            row = endpoint_clip(m, where, other)
        members.append(row)
        by_draw[c, d].append(row)
    rounds = []
    recovery = []
    aggregate = {}
    for c in ORDER[kind]:
        rows = []
        for d in DRAWS:
            clips = by_draw[c, d]
            if kind == "D11":
                values = fill_round([p for m in clips for p in m["points"]])
            else:
                values = endpoint_round(clips)
                recovery.append(
                    linked_recovery(c, d, clips, values, paired is not None)
                )
            rows.append(
                dict(
                    condition=c,
                    draw=d,
                    group=clips[0]["group"],
                    clips=len(clips),
                    **values,
                )
            )
        rounds.extend(rows)
        aggregate[c] = (
            fill_summary(c, rows) if kind == "D11" else endpoint_summary(c, rows)
        )
    if kind == "D11":
        saved = doc["rounds"]
        _same(
            saved,
            sorted(rounds, key=lambda r: (r["condition"], r["draw"])),
            "D11 逐轮统计",
        )
        _same(doc["D11"], aggregate, "D11 逐条件统计")
    else:
        _same(doc["D12"], list(aggregate.values()), "D12 逐轮或逐条件统计")
    return dict(
        roster=roster,
        members=members,
        rounds=rounds,
        summary=aggregate,
        linked_recovery=recovery,
    )


def _joint(receipt, manifest):
    meta = dict(
        schema=JOINT,
        entry="atsr-score",
        scope="synthetic-Verify",
        mode="Verify",
        formal=False,
    )
    _same({k: v for k, v in manifest.items() if k != "sources"}, meta, "联合清单性质")
    refs = manifest["sources"]
    need(refs.keys() == {"D11", "D12"}, "联合清单须提供 D11 与 D12")
    docs = {}
    for kind, ref in refs.items():
        need(
            ref.keys() == {"path", "sha256"} and isinstance(ref["path"], str),
            f"{kind} 清单字段不符",
        )
        path = Path(ref["path"])
        need(
            not path.is_absolute()
            and ".." not in path.parts
            and path.name == "verification.json"
            and path.as_posix() == ref["path"],
            f"{kind} 必须是清单下的相对回执路径",
        )
        docs[kind] = document(Path(receipt).parent / path, ref["sha256"])
    return docs, {k: r["sha256"] for k, r in refs.items()}


def rebuild(query, receipt, digest):
    need(query in TABLES, "未登记的缺失填补表")
    kind = TABLES[query]
    doc = document(receipt, digest)
    paired = None
    if doc["schema"] == JOINT:
        need(kind == "D12", "仅 D12 可附加 D11 关联核验")
        docs, pins = _joint(receipt, doc)
        doc = docs["D12"]
        fill = docs["D11"]
        companion = _replay(fill, "D11")
        for part, fields in (
            ("batch", ("id", "sha256")),
            ("upstream", ("seal", "prepared_sha256")),
        ):
            for field in fields:
                _same(doc[part][field], fill[part][field], f"联合清单 {part}/{field}")
        paired = {m["token"]: m for m in companion["members"]}
    else:
        docs, pins = {kind: doc}, {kind: digest}
    result = _replay(doc, kind, paired)
    meta = {
        k: {field: v for field, v in d.items() if field not in ("members", "rounds", k)}
        for k, d in docs.items()
    }
    source = dict(
        receipt_sha256=digest,
        scoring_sha256=pins,
        version={k: VERSIONS[k] for k in docs},
        batch=doc["batch"]["sha256"],
        upstream_seal=doc["upstream"]["seal"],
        member_sha256=fp(doc["members"]),
        metadata_sha256=fp(meta),
    )
    return dict(
        schema="atsr.presentation.recovery.v1",
        query=query,
        scope="synthetic-Verify",
        formal=False,
        formal_eligible=False,
        source=source,
        metadata=meta,
        order=list(ORDER[kind]),
        tolerance=dict(pixel=EPS_PX, normalized=EPS_ERROR),
        **result,
    )


def export(out, query, receipt, receipt_sha256, seal, binding):
    from .presentation_recovery_tables import publish

    need(seal is None and binding is None, "P4 仅用评分回执或关联清单")
    data = rebuild(query, receipt, receipt_sha256)
    root = out / query
    root.mkdir()
    info = publish(root, data)
    return dict(
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(root.iterdir())},
        source=data["source"],
        members=len(data["members"]),
        pieces=len(data["rounds"]),
        conditions=len(data["order"]),
        clips=len(data["roster"]),
        **info,
    )
