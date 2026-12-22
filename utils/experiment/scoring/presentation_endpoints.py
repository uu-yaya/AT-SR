"""§4.5.3 图 18。按合成片段核对端点、共同填补、入网特征与两种翻转范围。"""

import os
from pathlib import Path

import numpy as np

from utils.io import need, save, sha
from .. import recognition_contract as rc
from ..inputs.build import fingerprint as fp
from . import presentation_archive as archive
from . import presentation_59a as main
from . import presentation_control_values as controls
from .presentation_states import states

QUERY = "endpoint-predictions"
CONDITIONS = ("C5", "C6")
CONTROL = "w/o OFMR"
TOL = controls.TOL


def four_cells(clean, raw, ablated, full, labels):
    """两列按完整方法的正误分组。组内交叉计数不依赖偏移误差、填补或端点标记。"""
    need(
        all(x is not None for x in (clean, raw, ablated, full)),
        "图 18(b) 缺原始、受扰、消融或完整预测",
    )
    y = np.asarray(labels)
    gain, _ = main.flips(y, raw, full)
    pair, _ = main.flips(y, ablated, full)
    row = dict(clean="clean", raw="raw", full="full", full_minus_raw=gain)
    state = states(y, dict(clean=clean, raw=raw, full=full), row)
    cells = [[[], []], [[], []]]
    selected = []
    for i, (c, r, a, b, label) in enumerate(zip(clean, raw, ablated, full, labels, strict=True)):
        if c == label and r != label:
            selected.append(i)
            cells[int(a != label)][int(b != label)].append(i)
    matrix = [[len(v) for v in group] for group in cells]
    need(
        [sum(col) for col in zip(*matrix)] == [state["counts"][k] for k in ("101", "100")]
        and selected == [i for i, s in enumerate(state["codes"]) if s in ("101", "100")],
        "四格成员或两列合计与八态不符",
    )
    return dict(
        order=["correct", "incorrect"],
        matrix=matrix,
        cells=cells,
        members=selected,
        pf=matrix[1][0],
        nf=matrix[0][1],
        all=pair,
        from_raw=gain,
        states=state["counts"],
    ), state


def equal(a, b, where):
    need(
        a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"),
        f"{where} 记录不一致",
    )


def geometry(observed, occupied):
    """逐轨迹核对最近观测帧与权重。无端记 -1，不以负下标读取末帧。"""
    missing = ~observed & occupied[None, :, None]
    t, p, j = np.nonzero(missing)
    frames = np.arange(len(observed))[:, None]
    visible = observed[:, p, j]
    left = np.where(visible & (frames < t), frames, -1).max(axis=0)
    right = np.where(visible & (frames > t), frames, len(observed)).min(axis=0)
    right[right == len(observed)] = -1
    ends = np.column_stack((left, right))
    weights = (ends >= 0).astype(float)
    both = (ends >= 0).all(axis=1)
    weights[both, 1] = (t[both] - left[both]) / (right[both] - left[both])
    weights[both, 0] = 1 - weights[both, 1]
    return np.column_stack((t, p, j)), ends, weights


def links(points, ends, weights, written, movement, changes, original):
    """单片段内按帧、槽位、关节建双向索引。同一缺口的两端有改动也只计一次。"""
    locations = {}
    endpoints = []
    missing = []
    extra = []
    for i, ((t, p, j), frames, w, ok, delta, diff) in enumerate(
        zip(points, ends, weights, written, movement, changes, strict=True)
    ):
        refs = []
        modified = []
        for frame, offset in zip(frames, delta, strict=True):
            if frame < 0:
                continue
            key = (int(frame), int(p), int(j))
            moved = bool(np.linalg.norm(offset) > TOL)
            if key not in locations:
                locations[key] = len(endpoints)
                endpoints.append(dict(point=list(key), modified=moved, links=[]))
            ident = locations[key]
            need(endpoints[ident]["modified"] == moved, "共享端点修改状态冲突")
            endpoints[ident]["links"].append(i)
            refs.append(ident)
            if moved:
                modified.append(ident)
        changed = bool(ok and np.linalg.norm(diff) > TOL)
        missing.append(
            dict(
                point=[int(t), int(p), int(j)],
                native=not original[t, p, j],
                written=bool(ok),
                endpoints=refs,
                modified=modified,
                changed=changed,
            )
        )
        extra.append(
            dict(
                frames=frames.tolist(),
                weights=w.tolist(),
                endpoint_delta=delta.tolist(),
                coordinate_delta=diff.tolist() if ok else None,
                cancelled=bool(ok and len(modified) == 2 and not changed),
            )
        )
    counts = dict(
        endpoints=len(endpoints),
        missing=len(missing),
        modified_endpoints=sum(r["modified"] for r in endpoints),
        used=sum(r["written"] and bool(r["modified"]) for r in missing),
        changed=sum(r["changed"] for r in missing),
    )
    return dict(endpoints=endpoints, missing=missing, counts=counts), extra


def trace(original, raw, a, b, where):
    """仅检查已保存的插值关系与位移恒等式，不执行恢复。"""
    for key in ("frames", "persons", "joints", "occupied", "anchor"):
        equal(original[key], raw[key], f"{where}/{key}")
    for key in archive.OBSERVABLE:
        for item in (a, b):
            equal(raw[key], item[key], f"{where}/{key}")
    need(
        a["fill_scheme"].item() == "M-A" and b["fill_scheme"].item() == "M-B",
        f"{where} 端点来源反向",
    )

    def keys(data):
        return {k for k in data if k.startswith(("trace_", "fill_"))}

    shared = keys(a)
    need(shared == keys(b), f"{where} 对照字段不完整")
    for key in sorted(shared - {"fill_scheme", "fill_coordinates", "fill_endpoint_xy"}):
        equal(a[key], b[key], f"{where}/{key}")
    obs = raw["observed"]
    points, ends, weights = geometry(obs, raw["occupied"])
    idx = a["fill_idx"]
    need(
        idx.shape == (len(points), 4)
        and (idx[:, 0] == 0).all()
        and np.array_equal(idx[:, 1:], points),
        f"{where} 缺失点重复、缺少或错位",
    )
    equal(ends, a["fill_endpoints"], where + "/端点帧")
    equal(weights, a["fill_weights"], where + "/权重")
    t, p, j = points.T
    valid = ends >= 0
    row, side = np.nonzero(valid)
    src = ends[row, side], p[row], j[row]
    written = a["fill_written"]
    mask = np.zeros_like(obs)
    mask[t, p, j] = written
    equal(mask, a["fill_write"], where + "/写入位置")
    equal(obs | mask, a["fill_post_valid"], where + "/有效位置")
    need(not (written & ~valid.any(axis=1)).any(), f"{where} 无端点却已填补")
    for item, origin in ((a, raw["xy"]), (b, b["trace_xoff"])):
        coords = item["fill_endpoint_xy"]
        need(
            coords.shape == (*ends.shape, 2)
            and np.isnan(coords[~valid]).all()
            and np.isfinite(coords[valid]).all()
            and np.array_equal(coords[valid], origin[src]),
            f"{where} 端点来源坐标错误",
        )
        equal(item["fill_coordinates"][~mask], item["trace_xoff"][~mask], where + "/非填补位置")
    delta = np.zeros((*ends.shape, 2))
    delta[valid] = b["fill_endpoint_xy"][valid] - a["fill_endpoint_xy"][valid]
    changes = np.zeros((len(points), 2))
    changes[written] = b["fill_coordinates"][mask] - a["fill_coordinates"][mask]
    implied = (weights[:, :, None] * delta).sum(axis=1)
    need(
        np.isfinite(changes).all()
        and np.allclose(changes[written], implied[written], atol=1e-10, rtol=1e-12),
        f"{where} 填补位移与端点位移不一致",
    )
    return links(points, ends, weights, written, delta, changes, original["observed"])


def impact(data, directory, current, saved, where):
    names = [main.CLEAN, current["raw"], current["a"], current["b"]]
    groups = zip(
        *(data["pieces"][k] for k in names), current["templates"], saved["templates"], strict=True
    )
    for i, (*ids, template, source) in enumerate(groups):
        label = f"{where}/模板{i}"
        # 逐件重新核验摘要，避免两次读取间被换件。模板共享，片段统计时按实际成员展开。
        values = []
        for case in ids:
            with controls.raw(directory, data, case) as z:
                values.append(
                    {
                        k: z[k]
                        for k in z.files
                        if k in archive.OBSERVABLE or k.startswith(("trace_", "fill_"))
                    }
                )
        payload, vectors = trace(*values, label)
        need(
            fp(payload) == fp(source["figure18a"])
            and template["positions"] == [p["point"] for p in payload["missing"] if p["changed"]],
            f"{label} 端点、缺失点或改变位置错误",
        )
        payload["counts"].update(
            native=sum(m["native"] for m in payload["missing"]),
            common=sum(m["written"] for m in payload["missing"]),
            cancelled=sum(x["cancelled"] for x in vectors),
        )
        template.update(
            figure18a=payload, vectors=vectors, case_ids=dict(zip(names, ids, strict=True))
        )
    counts = [current["templates"][i]["figure18a"]["counts"] for i in data["assignment"]]
    totals = {k: sum(row[k] for row in counts) for k in counts[0]}
    indices = {k: [i for i, row in enumerate(counts) if row[k]] for k in totals}
    for k, values in (("counts", totals), ("members", indices)):
        controls.match(
            saved["figure18a"][k],
            {
                t: values[t]
                for t in ("endpoints", "missing", "modified_endpoints", "used", "changed")
            },
            where + "/18a/" + k,
        )
    need(indices["changed"] == current["indices"]["local"], f"{where} 局部变化片段不符")
    return dict(counts=totals, members=indices)


def rebuild(report, evidence, directory):
    expected = rc.expand(["18b/" + c for c in CONDITIONS])
    need(
        evidence["source"]["entry"] == archive.MATRIX
        and evidence["pieces"].keys() == expected.keys(),
        "图 18 需要原始、受扰、消融及完整的 19 份联合预测，仅表 62 不足",
    )
    pred, metrics = main.predictions(report, evidence)
    cfg = rc.config()
    data = dict(
        schema="atsr.presentation.endpoint-predictions.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        split=rc.SPLIT,
        members=rc.tokens(),
        roster=rc.roster(),
        classes=rc.CLASSES,
        draws=cfg["draws"],
        conditions=CONDITIONS,
        direction="w/o OFMR → AT-SR",
        tolerance=TOL,
        predictions=pred,
        metrics=metrics,
        excluded=[],
        table60=[],
        rows={},
        **evidence,
    )
    groups = controls.row_map(report, False)
    source = [r for r in report["table60"] if r["condition"] in CONDITIONS]
    y = data["labels"]
    for c in CONDITIONS:
        key = f"62/{c}/OFMR"
        saved = groups[key]
        group = controls.compare(data, key, saved, c, CONTROL)
        controls.scope(directory, data, group, saved)
        for current, original in zip(group["rounds"], saved["rounds"], strict=True):
            d = current["draw"]
            where = f"{key}/{d}"
            raw = rc.name(rc.RAW, c, d)
            names = [main.CLEAN, raw, current["a"], current["b"]]
            panel, state = four_cells(*(pred[k] for k in names), y)
            panel.update(original=main.CLEAN, raw=raw)
            need(fp(panel) == fp(original["figure18b"]), f"{where} 四格或翻转方向不符")
            controls.match(current, panel["all"], where + "/全组翻转")
            item = dict(condition=c, draw=d, **state)
            need(
                len(source) > len(data["table60"]) and fp(item) == fp(source[len(data["table60"])]),
                f"{where} 八态记录缺少或成员不符",
            )
            data["table60"].append(item)
            current.update(
                raw=raw,
                figure18b=panel,
                subset_status="nonempty" if panel["members"] else "empty",
                excluded=[i for i, s in enumerate(state["codes"]) if s not in ("101", "100")],
            )
            current["figure18a"] = impact(data, directory, current, original, where)
        data["rows"][c] = group
    need(len(data["table60"]) == len(source), "八态行数不符")
    return data


def export(out, query, receipt, receipt_sha256, seal, binding):
    from .presentation_endpoint_plot import draw

    need(query == QUERY, "未登记图表")
    receipt = Path(os.path.abspath(receipt))
    run = archive.document(receipt, receipt_sha256)
    need(run["entry"] == archive.MATRIX, "仅接受 P6 联合评分")
    sealed = (
        Path(os.path.abspath(seal))
        if seal
        else archive.sibling(receipt, archive.option(run["command"], archive.MATRIX), "seal.json")
    )
    report, evidence = archive.open_archive(
        receipt, receipt_sha256, sealed, binding, names=rc.expand(["18b/" + c for c in CONDITIONS])
    )
    data = rebuild(report, evidence, sealed.parent)
    root = out / query
    root.mkdir()
    save(root / "detail.json", data)
    result = draw(root, data)
    return dict(
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(root.iterdir())},
        members=len(data["members"]),
        pieces=len(data["pieces"]),
        cases=len(data["cases"]),
        source=data["source"],
        template="not_run",
        printing="not_run",
        **result,
    )
