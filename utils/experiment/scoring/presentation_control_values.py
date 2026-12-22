"""表 59(b)、62(a/b) 的同轮配对。只读已验封数据，不执行预测、修复或评分入口。"""

from io import BytesIO

import numpy as np

from utils.io import need
from .. import recognition_contract as rc
from ..inputs.build import fingerprint as fp
from ..inputs.manifests import content
from ..pad_contract import checked_bytes
from .presentation_59a import aggregate, flips, predictions
from .presentation_archive import MATRIX

CONTROL = "recognition-controls"
ABLATION = "recognition-ablation"
SCOPE = "module-scope"
FIELDS = ("local", "input", "prediction", "pf", "nf")
TOL = 1e-6
AUX = {
    "C0/Naive-Rep-vs-clean": (rc.CLEAN, "Naive-Rep"),
    "C0/AT-SR-vs-clean": (rc.CLEAN, rc.FULL),
    "C1/mask-vs-raw": (rc.RAW, "Mask-Only"),
    "C2/mask-vs-raw": (rc.RAW, "Mask-Only"),
}


def match(row, expected, where):
    """逐字段核对类型、身份及数值。不同投影只查自己的字段。"""
    for name, value in expected.items():
        need(name in row and fp(row[name]) == fp(value), f"{where}/{name} 缺失或不符")


def catalog(cfg):
    controls = {f"59b/{c}/{m}": (c, m) for c, m in cfg["table59b"]}
    ablated = {f"62/{c}/{m}": (c, "w/o " + m) for m, cs in cfg["table61"].items() for c in cs}
    joint = {k: v for k, v in controls.items() if v[0] in ("C5", "C6")} | ablated
    need(
        len(controls) == len(ablated) == 8 and list(joint.values()) == rc.comparisons(cfg),
        "对照或消融登记顺序错误",
    )
    return controls, ablated, joint


def sources(doc, evidence, names, *, interval=False):
    pieces = {}
    reused = set(doc["reused"])
    for name in names:
        ids = evidence["pieces"][name]
        key = fp(name)
        pieces[name] = dict(
            job=key,
            source=doc["ticket"]["jobs"][key]["source"],
            templates=ids,
            reused=[i for i, ident in enumerate(ids) if ident in reused],
            calls=[evidence["cases"][ident]["call"] for ident in ids],
        )
        if interval:
            pieces[name].update(
                metrics=evidence["metrics"][name],
                predictions_sha256=fp(evidence["predictions"][name]),
            )
    result = dict(
        model=doc["before"],
        ticket_sha256=doc["grant"]["ticket_sha256"],
        members_sha256=fp(rc.tokens()),
        previous=doc["previous"],
        pieces=pieces,
    )
    if interval:
        result["assignment"] = evidence["assignment"]
    return result


def members(data, row):
    """按联合名册重建逐片段键及左右模板，不依赖已汇总的正确数。"""
    a, b = row["a"], row["b"]
    pred = data["predictions"]
    return [
        dict(
            index=i,
            token=t,
            key=k,
            a_case=data["pieces"][a][slot],
            b_case=data["pieces"][b][slot],
            a_correct=pred[a][i] == y,
            b_correct=pred[b][i] == y,
        )
        for i, (t, k, y, slot) in enumerate(
            zip(data["members"], data["roster"], data["labels"], data["assignment"], strict=True)
        )
    ]


def pair(data, a, b, draw):
    left, right = (np.asarray(data["predictions"][name]) for name in (a, b))
    y = np.asarray(data["labels"])
    counts, indices = flips(y, left, right)
    ids = np.asarray([k[1] for k in data["roster"]])
    videos = []
    for video in sorted(set(ids.tolist())):
        mask = ids == video
        x, z = (int(((p == y) & mask).sum()) for p in (left, right))
        videos.append(dict(video=video, n=int(mask.sum()), left=x, right=z, net=z - x))
    p, q = (data["metrics"][name] for name in (a, b))
    mpca = None if None in (p["mpca"], q["mpca"]) else 100 * (q["mpca"] - p["mpca"])
    return dict(
        a=a, b=b, draw=draw, **counts, videos=videos, a_mca=p["mca"], b_mca=q["mca"], mpca_pp=mpca
    ), indices


def summary(rounds):
    return {k: aggregate([r[k] for r in rounds]) for k in ("a_mca", "b_mca", "pp", "mpca_pp")}


def compare(data, key, saved, condition, method, full=rc.FULL):
    rounds = []
    draws = [None] if condition == "C0" else data["draws"]
    need(len(saved["rounds"]) == len(draws), f"{key} 轮次不全")
    for draw, original in zip(draws, saved["rounds"], strict=True):
        a, b = rc.name(method, condition, draw), rc.name(full, condition, draw)
        row, idx = pair(data, a, b, draw)
        if key.startswith("59b/") and condition in ("C5", "C6"):
            refs = members(data, row)
            match(original, dict(references=refs), f"{key}/{draw}")
            row["references_sha256"] = fp([a, b, draw, refs])
        match(original, row, f"{key}/{draw}")
        rounds.append(dict(**row, flips=idx))
    stats = summary(rounds)
    match(saved, stats, key)
    return dict(key=key, condition=condition, method=method, full=full, rounds=rounds, **stats)


def row_map(report, controls):
    cfg = rc.config()
    table, method = ("table59b", "method") if controls else ("table62", "module")
    if not controls:
        match(report, dict(table61=cfg["table61"]), table)
    registered = catalog(cfg)[0 if controls else 1]
    originals = report[table]
    need(len(originals) == len(registered), f"{table} 需要八行")
    for key, row in zip(registered, originals, strict=True):
        _, c, m = key.split("/")
        match(row, {"condition": c, method: m}, key)
        if not controls:
            match(row, dict(control="w/o " + m, full=rc.FULL), key)
        elif c not in ("C5", "C6"):
            need("interval" not in row, f"{key} 未登记区间")
    return dict(zip(registered, originals, strict=True))


def raw(directory, data, case):
    return np.load(
        BytesIO(
            checked_bytes((directory / (case + ".npz")).absolute(), data["cases"][case]["file"])
        ),
        allow_pickle=False,
    )


def cost(directory, data, method):
    """C0 在全窗已观测点上核对实际移动、接受但未动及受影响的片段。"""
    templates = []
    for case in data["pieces"][rc.name(method, "C0", None)]:
        with raw(directory, data, case) as r:
            obs = r["observed"]
            moved = np.linalg.norm(r["fill_coordinates"] - r["xy"], axis=-1)
            take = r["trace_sor_accepted" if method == rc.FULL else "accepted"]
            changed = obs & (moved > TOL)
            need(
                np.isfinite(moved[obs]).all() and not (changed & ~take).any(), f"C0/{method}/{case}"
            )
            templates.append(
                dict(
                    n=int(obs.sum()),
                    modified=np.argwhere(changed).tolist(),
                    distances=moved[changed].tolist(),
                    unchanged=np.argwhere(take & ~changed).tolist(),
                )
            )
    rows = [templates[i] for i in data["assignment"]]
    clips = [i for i, r in enumerate(rows) if r["modified"]]
    n = sum(r["n"] for r in rows)
    d = [v for r in rows for v in r["distances"]]
    distance = (
        dict(mean=float(np.mean(d)), median=float(np.median(d)), p95=float(np.quantile(d, 0.95)))
        if d
        else None
    )
    return dict(
        templates=templates,
        n=n,
        changed=len(d),
        umr=len(d) / n if n else None,
        distance_px=distance,
        clips=clips,
        clip_count=len(clips),
        accepted_unchanged=sum(len(r["unchanged"]) for r in rows),
    )


def auxiliary(report, data, directory):
    items = {}
    need(
        report["auxiliary"].keys() == AUX.keys() and report["c0"].keys() == {"Naive-Rep", rc.FULL},
        "C0 代价或辅助对照不完整",
    )
    for key, (a, b) in AUX.items():
        c = key.split("/")[0]
        item = compare(data, key, report["auxiliary"][key], c, a, b)
        if c == "C0":
            item["cost"] = cost(directory, data, b)
            row = {k: v for k, v in item["rounds"][0].items() if k != "flips"}
            match(report["c0"][b], dict(**item["cost"], pair=row), key)
        items[key] = item
    return items


def moved(x, y):
    need(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "坐标无效")
    return np.linalg.norm(x - y, axis=-1) > TOL


def local(module, a, b, where):
    if module == "ITRC":
        idx = a["sor_idx"]
        need(np.array_equal(idx, b["trace_sor_idx"]), f"{where} 候选点错位")
        u, v = a["sor_available"], b["trace_sor_available"]
        both, change = u & v, u ^ v
        change[both] = moved(a["sor_candidate_xy"][both], b["trace_sor_candidate_xy"][both])
        return idx[change, 1:].tolist()
    if module == "SCG":
        return np.argwhere(moved(a["xoff"], b["trace_xoff"])).tolist()
    need(module == "OFMR", f"{where} 消融方法不符")
    u, v = a["fill_write"], b["fill_write"]
    both, change = u & v, u ^ v
    change[both] = moved(a["fill_coordinates"][both], b["fill_coordinates"][both])
    return np.argwhere(change).tolist()


def template(module, a, b, saved, where):
    x, y = a["features"], b["features"]
    need(
        x.shape == y.shape
        and x.dtype == y.dtype == np.float32
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        f"{where} 入网精度或数值无效",
    )
    diff = np.abs(x.astype(np.float64) - y) > TOL
    if module == "RMFM":
        # 以实际入网的两个 float32 张量为准。构建态只用于核对转换来源。
        pre, post = a["pre"], b["post"]
        need(
            np.array_equal(pre.astype(np.float32), x)
            and np.array_equal(post.astype(np.float32), y),
            f"{where} C14 转换来源错误",
        )
        positions = np.argwhere(diff[..., 0]).tolist()
        match(
            saved["precision"]["float32"],
            dict(pre=content(x), post=content(y), changed=positions),
            where,
        )
    else:
        positions = local(module, a, b, where)
    result = dict(
        local=bool(positions),
        positions=positions,
        input=bool(diff.any()),
        components=int(diff.sum()),
    )
    match(saved, result, where)
    result["input_positions"] = np.argwhere(diff[..., 0]).tolist()
    return result


def locations(assignment, templates, left, right, labels):
    ids = np.asarray(assignment)
    a, b, y = map(np.asarray, (left, right, labels))
    need(ids.shape == a.shape == b.shape == y.shape, "五组片段长度不一致")
    masks = dict(
        local=np.asarray([r["local"] for r in templates])[ids],
        input=np.asarray([r["input"] for r in templates])[ids],
        prediction=a != b,
        pf=(a != y) & (b == y),
        nf=(a == y) & (b != y),
    )
    return {k: np.flatnonzero(v).tolist() for k, v in masks.items()}


def scope(directory, data, row, saved):
    module = row["key"].split("/")[-1]
    for current, original in zip(row["rounds"], saved["rounds"], strict=True):
        a, b = current["a"], current["b"]
        loc = f"{row['key']}/{current['draw']}"
        templates = []
        for i, (u, v, src) in enumerate(
            zip(data["pieces"][a], data["pieces"][b], original["templates"], strict=True)
        ):
            with raw(directory, data, u) as x, raw(directory, data, v) as y:
                t = template(module, x, y, src, f"{loc}/{i}")
            # 已验的 P6 联合版本没有阈下翻转。新版本需单独验证冷回放凭据。
            need(
                src["replayed_flip"] is False
                and (
                    t["input"] or data["cases"][u]["prediction"] == data["cases"][v]["prediction"]
                ),
                f"{loc}/{i} 缺独立阈下翻转回放证据",
            )
            templates.append(t)
        indices = locations(
            data["assignment"],
            templates,
            data["predictions"][a],
            data["predictions"][b],
            data["labels"],
        )
        counts = {k: len(v) for k, v in indices.items()}
        if module == "RMFM":
            need(indices["local"] == indices["input"], f"{loc} C14 片段不符")
        need(
            counts["prediction"] == counts["pf"] + counts["nf"] + current["wrong_to_wrong"],
            f"{loc} 类别变化不闭合",
        )
        match(original, dict(indices=indices, counts=counts), loc)
        current.update(indices=indices, counts=counts, templates=templates)
    row["counts"] = {k: aggregate([r["counts"][k] for r in row["rounds"]]) for k in FIELDS}
    match(saved, dict(counts=row["counts"]), row["key"])


def rebuild(report, evidence, query, doc, directory):
    need(evidence["source"]["entry"] == MATRIX, "需要 P6 联合评分")
    cfg = rc.config()
    pred, stats = predictions(report, evidence)
    data = dict(
        schema=f"atsr.presentation.{query}.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        query=query,
        unit="clip",
        excluded=[],
        split=rc.SPLIT,
        members=rc.tokens(),
        roster=rc.roster(),
        classes=rc.CLASSES,
        draws=cfg["draws"],
        predictions=pred,
        metrics=stats,
        **evidence,
    )
    controls = query == CONTROL
    originals = row_map(report, controls)
    registered = catalog(cfg)[0 if controls else 1]
    rows = {key: compare(data, key, originals[key], *spec) for key, spec in registered.items()}
    data.update(rows=rows, order=list(rows), tolerance=TOL)
    if controls:
        data["auxiliary"] = auxiliary(report, data, directory)
    else:
        data["table62_sources"] = sources(doc, data, rc.expand(["62"]))
        match(report, dict(table62_sources=data["table62_sources"]), "表 62")
        if query == SCOPE:
            for key, row in rows.items():
                scope(directory, data, row, originals[key])
    return data
