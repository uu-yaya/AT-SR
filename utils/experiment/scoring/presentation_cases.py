"""图 20。只读已验收的联合合成关联记录，先按片段误差选例，再定位关节。"""

from copy import deepcopy
from fractions import Fraction
from io import BytesIO
from math import fsum, isfinite
from statistics import median

import numpy as np

from utils.io import need, save, sha
from utils.readers.anatomy import COCO, torso_scales
from .. import recognition_contract as rc
from ..inputs.build import fingerprint as fp
from ..pad_contract import checked_bytes
from . import presentation_archive as archive
from .presentation_59a import CLEAN, predictions

QUERY = "repair-predictions"
SCHEMA = "atsr.presentation.repair-predictions.v1"
CONDITIONS = ("C5", "C6")
GROUPS = {"corrected": ["101", "001"], "still_wrong": ["100", "000"]}
RULE = dict(
    clip="evaluated and mean(Xrep error - Xin error) < 0",
    point="accepted and displacement_px > epsilon_px and gain > epsilon_error",
    epsilon_px=1e-6,
    epsilon_error=1e-6,
    point_order=["slot", "joint", "window_frame"],
    final_selection="P7",
)


def policy():
    return dict(
        source_rule=deepcopy(RULE),
        scope="synthetic-Verify",
        formal_freeze=None,
        protocol="§3.6.4 / §4.6.1",
        groups=deepcopy(GROUPS),
        conditions=list(CONDITIONS),
        draws=rc.config()["draws"],
        order=[
            "same condition if possible",
            "first qualifying draw per group",
            "distance from signed median",
            "video",
            "clip",
        ],
        local=[
            "accepted",
            "changed",
            "beneficial",
            "distance from median G",
            *RULE["point_order"],
        ],
        scale="max absolute displayed margin across all selected states, symmetric",
    )


def nme(points):
    """按共同点计算最终减受扰；局部筛选不缩小片段分母。"""
    rows, local, before, after = [], [], [], []
    for i, p in enumerate(points):
        ref, x, y = (
            np.asarray(p[k], dtype=np.float64) for k in ("reference", "xin", "xrep")
        )
        need(
            all(v.shape == (2,) and np.isfinite(v).all() for v in (ref, x, y)),
            f"坐标无效 {p['point']}",
        )
        shift = float(np.linalg.norm(y - x))
        scale = p["scale"]
        a = b = gain = None
        if scale is not None:
            need(scale > 0 and isfinite(scale), "参考躯干尺度无效")
            a, b = (float(np.linalg.norm(v - ref) / scale) for v in (x, y))
            gain = a - b
            need(isfinite(gain), "偏移误差非有限")
            before.append(a)
            after.append(b)
            if (
                p["status"] == "accepted"
                and shift > RULE["epsilon_px"]
                and gain > RULE["epsilon_error"]
            ):
                local.append(i)
        rows.append(dict(**p, before=a, after=b, gain=gain, displacement_px=shift))
    n = len(before)
    return dict(
        points=rows,
        total=len(rows),
        count=n,
        invalid_scale=len(rows) - n,
        local_indices=local,
        before=fsum(before) / n if n else None,
        after=fsum(after) / n if n else None,
        delta=fsum(b - a for a, b in zip(before, after, strict=True)) / n
        if n
        else None,
        reason=None if n else "no evaluable offset",
    )


def _load(directory, ident, case):
    keys = ["xy", "observed", "frames", "persons", "joints", "anchor"]
    if case["method"] == rc.FULL:
        keys += [
            "trace_alarm",
            "trace_sor_idx",
            "trace_sor_available",
            "trace_sor_accepted",
            "trace_xoff",
            "fill_coordinates",
            "fill_post_valid",
        ]
    path = directory / (ident + ".npz")
    with np.load(BytesIO(checked_bytes(path, case["file"])), allow_pickle=False) as z:
        return {k: z[k] for k in keys}


def _template(poses, base, window, saved, where):
    clean, raw, full = poses
    fields = ("direction_id", "miss_id", "off_id")
    need(all(window[k] == saved[k] for k in fields), f"{where} 扰动来源不符")
    directions = base["records"]["direction_id"][window["direction_id"]]
    need(
        all(
            directions[k] == window[k]
            for k in ("source_id", "draw", "video", "anchor", "direction_id", "off_id")
        ),
        f"{where} 方向清单身份不符",
    )
    ids = dict(source_frames=saved["source_frames"], persons=saved["persons"])
    for pose in poses:
        need(
            pose["frames"].tolist() == ids["source_frames"]
            and pose["persons"].tolist() == ids["persons"]
            and pose["joints"].tolist() == list(range(len(COCO)))
            and int(pose["anchor"]) == window["anchor"],
            f"{where} 帧或原始槽位不符",
        )
    need(
        np.array_equal(raw["xy"], full["xy"])
        and np.array_equal(raw["observed"], full["observed"]),
        f"{where} 受扰与完整方案未使用同一输入",
    )
    xy = clean["xy"]
    obs = clean["observed"] & np.isfinite(xy).all(-1) & (xy != 0).any(-1)
    scales, _ = torso_scales(xy, obs, COCO)
    available = {
        tuple(idx[1:]): bool(v)
        for idx, v in zip(
            full["trace_sor_idx"], full["trace_sor_available"], strict=True
        )
    }
    points = []
    seen = set()
    for r in directions["points"]:
        slot, joint, t = r["point"]
        k = (t, slot, joint)
        need(
            k not in seen
            and all(
                type(i) is int and 0 <= i < n for i, n in zip(k, obs.shape, strict=True)
            ),
            f"{where} 人工偏移索引错误 {k}",
        )
        seen.add(k)
        need(
            obs[k]
            and raw["observed"][k]
            and full["fill_post_valid"][k]
            and r["frame"] == ids["source_frames"][t]
            and r["landings"][-1] == raw["xy"][k].tolist()
            and np.array_equal(full["trace_xoff"][k], full["fill_coordinates"][k]),
            f"{where} 人工偏移或最终坐标错位 {k}",
        )
        if not full["trace_alarm"][k]:
            status = "missed"
        elif not available[k]:
            status = "unavailable"
        else:
            status = "accepted" if full["trace_sor_accepted"][k] else "rejected"
        s = float(scales[slot])
        points.append(
            dict(
                point=r["point"],
                frame=r["frame"],
                reference=xy[k].tolist(),
                xin=raw["xy"][k].tolist(),
                xrep=full["fill_coordinates"][k].tolist(),
                status=status,
                scale=s if isfinite(s) and s > 0 else None,
            )
        )
    result = nme(points)
    need(
        fp(result) == fp(saved["nme_off"]), f"{where} 偏移点、逐点误差或局部筛选不一致"
    )
    reasons = []
    for p in result["points"]:
        if p["gain"] is None:
            reasons.append("invalid_scale")
        elif p["status"] != "accepted":
            reasons.append(p["status"])
        elif p["displacement_px"] <= RULE["epsilon_px"]:
            reasons.append("unchanged")
        elif p["gain"] <= RULE["epsilon_error"]:
            reasons.append("not_beneficial")
        else:
            reasons.append("eligible")
    return dict(
        **ids,
        **{k: window[k] for k in fields},
        anchor=window["anchor"],
        nme_off=result,
        local_eligibility=reasons,
    )


def population(codes, deltas):
    """每片段每轮最多进入一个组。保留全部轮内索引，未定义与未下降分别登记。"""
    groups = {}
    for name, states in GROUPS.items():
        all_ids = [i for i, c in enumerate(codes) if c in states]
        valid = [i for i in all_ids if deltas[i] is not None]
        lower = [i for i in valid if deltas[i] < 0]
        groups[name] = dict(
            states=states,
            total=len(all_ids),
            evaluable=len(valid),
            lower=len(lower),
            indices=all_ids,
            evaluable_indices=valid,
            selected_indices=lower,
        )
    return groups


def _nearest(indices, value, identity):
    # 偶数项的中点用精确分数比较，防止浮点中点的舍入破坏等距次序。
    values = {i: Fraction(value(i)) for i in indices}
    center = median(values.values())
    index = min(indices, key=lambda i: (abs(values[i] - center), identity(i)))
    return index, float(center)


def select(rounds, roster, assignment):
    """轮次按冻结顺序查找。允许两类来自同一片段的不同轮次。"""
    by_condition = {}
    for c in CONDITIONS:
        by_condition[c] = {}
        for group in GROUPS:
            for i, row in enumerate(rounds):
                if row["condition"] == c and row["figure20"][group]["lower"]:
                    by_condition[c][group] = i
                    break
    shared = next(
        (c for c in CONDITIONS if by_condition[c].keys() == GROUPS.keys()), None
    )
    chosen = []
    omitted = {}
    for group in GROUPS:
        c = shared or next((c for c in CONDITIONS if group in by_condition[c]), None)
        if not c:
            omitted[group] = "no eligible clip across all verified draws"
            continue
        r = by_condition[c][group]
        row = rounds[r]
        indices = row["figure20"][group]["selected_indices"]
        i, center = _nearest(
            indices, row["delta_nme_off"].__getitem__, lambda j: roster[j][1:]
        )
        stats = row["templates"][assignment[i]]["nme_off"]
        local = stats["local_indices"]
        points = stats["points"]
        j, g_center = (
            _nearest(local, lambda k: points[k]["gain"], lambda k: points[k]["point"])
            if local
            else (None, None)
        )
        chosen.append(
            dict(
                group=group,
                condition=c,
                draw=row["draw"],
                round_index=r,
                index=i,
                member=roster[i],
                template=assignment[i],
                code=row["codes"][i],
                clip_median=center,
                point_index=j,
                gain_median=g_center,
                point_reason=None if local else "no beneficial changed accepted point",
            )
        )
    return dict(
        shared_condition=shared,
        first_round_indices=by_condition,
        chosen=chosen,
        omitted=omitted,
    )


def _rounds(report, evidence, base, poses):
    pred, _ = predictions(report, evidence)
    order = [(c, d) for c in CONDITIONS for d in rc.config()["draws"]]
    records = report["association"]
    need(type(records) is list and len(records) == len(order), "图 20 条件或轮次缺失")
    rows = []
    for (c, d), rec in zip(order, records):
        where = f"{c}/{d}"
        states = [CLEAN, rc.name(rc.RAW, c, d), rc.name(rc.FULL, c, d)]
        windows = base["windows"][where]
        need(
            (rec["condition"], rec["draw"]) == (c, d) and rec["states"] == states,
            f"{where} 轮次或方案错位",
        )
        templates = []
        for j, (w, saved) in enumerate(zip(windows, rec["templates"], strict=True)):
            ids = [evidence["pieces"][k][j] for k in states]
            template = _template(
                [poses[k] for k in ids], base, w, saved, f"{where} 模板 {j}"
            )
            templates.append(dict(**template, cases=ids))
        codes = [
            "".join("1" if pred[k][i] == y else "0" for k in states)
            for i, y in enumerate(evidence["labels"])
        ]
        deltas = [templates[j]["nme_off"]["delta"] for j in evidence["assignment"]]
        support = population(codes, deltas)
        for k, v in (
            ("codes", codes),
            ("delta_nme_off", deltas),
            ("figure20", support),
        ):
            need(fp(v) == fp(rec[k]), f"{where} 片段状态或母集不符 {k}")
        reasons = [
            "raw_correct"
            if code[1] == "1"
            else "no_evaluable_offset"
            if delta is None
            else "not_lower"
            if delta >= 0
            else "eligible"
            for code, delta in zip(codes, deltas, strict=True)
        ]
        rows.append(
            dict(
                condition=c,
                draw=d,
                states=states,
                templates=templates,
                codes=codes,
                delta_nme_off=deltas,
                figure20=support,
                eligibility=reasons,
            )
        )
    return rows


def _scene(chosen, row, poses):
    template = row["templates"][chosen["template"]]
    point_index = chosen["point_index"]
    if point_index is None:
        return None
    point = template["nme_off"]["points"][point_index]
    slot, joint, t = point["point"]
    frame = point["frame"] + chosen["member"][2] - template["anchor"]
    states = []
    for n, (case, field) in enumerate(
        zip(template["cases"], ("reference", "xin", "xrep"))
    ):
        pose = poses[case]
        xy = pose["fill_coordinates" if n == 2 else "xy"][t]
        valid = pose["fill_post_valid" if n == 2 else "observed"][t]
        need(
            valid[slot, joint] and xy[slot, joint].tolist() == point[field],
            "目标关节与原坐标不符",
        )
        states.append(
            [
                [v.tolist() if ok else None for v, ok in zip(person, mask, strict=True)]
                for person, mask in zip(xy, valid, strict=True)
            ]
        )
    return dict(
        kind="original_pose_panorama",
        frame=frame,
        slot=slot,
        joint=joint,
        window_frame=t,
        template_frame=point["frame"],
        name=COCO[joint],
        gain=point["gain"],
        skeletons=states,
    )


def rebuild(receipt, digest, seal=None, binding=None):
    run = archive.document(receipt, digest)
    need(run["entry"] == archive.MATRIX, "图 20 需要含关联记录的 P6 联合评分")
    sealed = seal or archive.sibling(
        receipt, archive.option(run["command"], archive.MATRIX), "seal.json"
    )
    private = binding or archive.sibling(
        receipt, archive.option(run["command"], "--binding"), "binding.json"
    )
    names = rc.expand(["59a/C5", "59a/C6"])
    report, evidence = archive.open_archive(
        receipt, digest, sealed, private, names=names
    )
    need(
        evidence["pieces"].keys() == names.keys()
        and fp(report["figure20_rule"]) == fp(RULE),
        "图 20 方案或规则不符",
    )
    base = archive.document(private, evidence["source"]["grant"]["binding_sha256"])[
        "base"
    ]
    poses = {
        i: _load(sealed.resolve().parent, i, case)
        for i, case in evidence["cases"].items()
    }
    rows = _rounds(report, evidence, base, poses)
    selected = select(rows, report["roster"], evidence["assignment"])
    examples = []
    for item in selected["chosen"]:
        row = rows[item["round_index"]]
        stats = row["templates"][item["template"]]["nme_off"]
        states = []
        for k in row["states"]:
            state = report["records"][k][item["index"]]
            states.append(
                dict(
                    **state, piece=k, scores=evidence["cases"][state["case"]]["scores"]
                )
            )
        examples.append(
            dict(
                selection=item,
                states=states,
                scene=_scene(item, row, poses),
                **{
                    k: stats[k]
                    for k in (
                        "before",
                        "after",
                        "delta",
                        "count",
                        "total",
                        "invalid_scale",
                    )
                },
            )
        )
    rules = policy()
    return dict(
        schema=SCHEMA,
        mode="synthetic-Verify",
        formal_eligible=False,
        rules=rules,
        rules_sha256=fp(rules),
        classes=report["classes"],
        roster=report["roster"],
        rounds=rows,
        selection=selected,
        examples=examples,
        **evidence,
    )


def export(out, query, receipt, receipt_sha256, seal, binding):
    from .presentation_case_plot import publish

    need(query == QUERY, "非图 20 请求")
    data = rebuild(receipt, receipt_sha256, seal, binding)
    root = out / query
    root.mkdir()
    save(root / "detail.json", data)
    info = publish(root, data)
    return dict(
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(root.iterdir())},
        source=data["source"],
        pieces=len(data["pieces"]),
        cases=len(data["cases"]),
        members=len(data["roster"]),
        **info,
    )
