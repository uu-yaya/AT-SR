"""图 19 的逐点回查。只在既有封存上核特征，保留零值、未命中项及最后一对位移。"""

from math import fsum

import numpy as np
from utils.io import need
from ..inputs.build import fingerprint as fp
from ..inputs.manifests import content
from ..pad_contract import ROOT, arrays_id
from .presentation_archive import document
from . import presentation_residual_evidence as ev

GRAPH = "6b0a0033bb4b6ed09c92bcbe8a04bc301fb6049068440007a198641f26abf1f5"
PRIORITY = ("J_relative", "V_1", "M_1")
MOTION = {"V_1": 1, "M_1": 3}


def layout():
    graph = document(ROOT / "atsr/resources/volleyball/graph.json", GRAPH)
    return dict(center=graph["center"], parent=graph["connect_joint"])


def same(x, y, where):
    need(
        x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y, equal_nan=True),
        f"{where} 身份或取值错误",
    )


def reference(z, graph, filled=False):
    points = dict(
        raw=z["fill_coordinates" if filled else "xy"],
        observed=z["fill_post_valid" if filled else "observed"],
        ball=z["ball"][10:30],
    )
    return ev.reference(points, graph)


def audit(z, ref, remain, graph, where, enabled=True):
    """按实际原始依赖检验已存构建态、屏蔽规则与单精度入网值。"""
    pre, post = z["pre"][..., 0], z["post"][..., 0]
    dep = ev.dependencies(remain, z["occupied"], graph)
    same(dep, z["dependencies"], where + "/依赖掩码")
    same(pre, ref, where + "/构建值")
    angle = np.zeros_like(dep)
    angle[2, 2:] = True
    need(
        pre.dtype == post.dtype == np.float64
        and np.isfinite(pre).all()
        and np.isfinite(post).all()
        and np.array_equal(pre[~dep], post[~dep])
        and not post[dep & ~angle].any()
        and (abs(post[dep & angle] - np.pi / 2) <= ev.TOL).all(),
        f"{where} 屏蔽值不符",
    )
    same((post if enabled else pre)[..., None].astype(np.float32), z["features"], where + "/入网值")
    return post


def inputs(poses, record, graph, where):
    clean, full = poses["clean"], poses["full"]
    for name, z in poses.items():
        for key in ("frames", "persons", "occupied", "ball_frames", "ball", "anchor"):
            same(clean[key], z[key], f"{where}/{name}/{key}")
        if name != "clean":
            for key in ("xy", "observed"):
                same(full[key], z[key], f"{where}/{name}/{key}")
    seen, occ = clean["observed"], clean["occupied"]
    slots = clean["persons"]
    missing = seen & ~full["observed"]
    added = sorted([int(slots[s]), j, t] for t, s, j in np.argwhere(missing).tolist())
    need(
        clean["frames"].tolist() == clean["ball_frames"][10:30].tolist()
        and np.array_equal(clean["frames"], int(clean["anchor"]) + np.arange(-10, 10))
        and len(set(slots.tolist())) == len(slots)
        and int(clean["anchor"]) == record["anchor"]
        and not (~seen & full["observed"]).any()
        and added == sorted(record["added"]),
        f"{where} 人工缺失、帧号或槽位错误",
    )
    ref, observed = reference(clean, graph)
    same(observed, seen, where + "/原始观测")
    same(ref[..., None].astype(np.float32), clean["features"], where + "/原始特征")
    remain = full["fill_M_remain"]
    same(occ[None, :, None] & ~full["fill_post_valid"], remain, where + "/剩余缺失")
    need(not (remain & full["observed"]).any(), f"{where} 剩余缺失状态错误")
    before, _ = reference(full, graph, True)
    after = audit(full, before, remain, graph, where + "/完整")
    return ref, observed, missing, remain, before, after


def pairs(clean, raw, full, saved):
    seen = clean["observed"]
    available = seen[:-1] & seen[1:]
    left, right = raw["observed"][:-1], raw["observed"][1:]
    masks = dict(
        enter=left & ~right, inside=~left & ~right, leave=~left & right, other=left & right
    )
    valid = full["fill_post_valid"]
    remaining = ~(valid[:-1] & valid[1:])
    lengths = {}
    for name, xy, obs in (
        ("clean", clean["xy"], seen),
        ("raw", raw["xy"], raw["observed"]),
        ("full", full["fill_coordinates"], valid),
    ):
        lengths[name] = np.linalg.norm(np.diff(np.where(obs[..., None], xy, 0.0), axis=0), axis=-1)
    n = int(available.sum())
    need(n == saved["total"] and saved["groups"].keys() == masks.keys(), "位移总数错误")
    for key, mask in masks.items():
        included = available & mask
        group = saved["groups"][key]
        m = int(included.sum())
        ev.verify(
            group,
            dict(
                indices=np.argwhere(included).tolist(),
                n=m,
                remaining=np.argwhere(included & remaining).tolist(),
                unfilled=int((included & remaining).sum()),
                displacement_px={k: x[included].tolist() for k, x in lengths.items()},
            ),
            f"相邻位移 {key}",
        )
    return available, lengths


def gaps(missing, observed, ok, slots):
    """先看轨迹内的连续缺口，起帧上限只作用于图中案例，不改 19 个相邻对。"""
    accepted = []
    rejected = []
    for s, j in np.argwhere(missing.any(0)).tolist():
        edges = np.diff(np.r_[0, missing[:, s, j].astype(int), 0])
        for start, end in zip(
            np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist(), strict=True
        ):
            point = [int(slots[s]), j, start]
            node = 18 * s + j
            if end - start != 5:
                reason = "length"
            elif not 1 <= start <= 13:
                reason = "boundary_outside_0_17"
            elif not (observed[start - 1, s, j] and observed[end, s, j]):
                reason = "unobserved_neighbor"
            elif not all(ok[k, 0, t, node] for k in MOTION.values() for t in (start - 1, end - 1)):
                reason = "undefined_boundary"
            else:
                accepted.append(point)
                continue
            rejected.append(dict(point=point, length=end - start, reason=reason))
    return sorted(accepted), rejected


def boundary(poses, record, graph, saved, where):
    clean, raw, mask, full = (poses[k] for k in ("clean", "raw", "mask", "full"))
    ref, seen, missing, _, _, after = inputs(poses, record, graph, where)
    pre, _ = reference(raw, graph)
    same(pre[..., None].astype(np.float32), raw["features"], where + "/受扰特征")
    occupied = raw["occupied"]
    masked = audit(mask, pre, ~raw["observed"] & occupied[None, :, None], graph, where + "/仅屏蔽")
    values = dict(clean=ref, raw=pre, mask=masked, full=after)
    ok = ev.defined(occupied) & ~ev.dependencies(
        ~seen, occupied, graph, ~(clean["ball"][10:30] != 0).any(1)
    )
    for tensor in values.values():
        ok &= np.isfinite(tensor)
    hit = ok & ev.dependencies(missing, occupied, graph)
    available, lengths = pairs(clean, raw, full, saved["pairs"])
    counts = {}
    for name, k in MOTION.items():
        t, node = np.nonzero(ok[k, 0, :18])
        loc = (k, 0, t, node)
        part = saved["motion"][name]["figure19a"]
        expected = dict(
            index=np.column_stack([t, node]).tolist(),
            hit=hit[loc].tolist(),
            last_pair=None,
            errors={s: abs(x[loc] - ref[loc]).tolist() for s, x in values.items() if s != "clean"},
        )
        need(fp(expected) == fp(part), f"{where}/{name} 受影响分量或横向一步差分错误")
        counts[name] = dict(available=len(t), hit=int(hit[loc].sum()), sha256=fp(expected))
    slots = clean["persons"].tolist()
    candidates, excluded = gaps(missing, raw["observed"], ok, slots)
    result = dict(
        candidates=candidates,
        excluded=excluded,
        comparable=counts,
        pair_count=int(available.sum()),
        pairs_sha256=fp(saved["pairs"]),
    )
    if not candidates:
        return result, None
    slot, j, start = candidates[0]
    s = slots.index(slot)
    node = 18 * s + j
    sequence = []
    for t in range(19):
        motion = {}
        for name, k in MOTION.items():
            loc = (k, 0, t, node)
            if t >= 18 or not ok[loc]:
                motion[name] = None
                continue
            x = {q: float(v[loc]) for q, v in values.items()}
            motion[name] = dict(
                index=list(loc),
                hit=bool(hit[loc]),
                values=x,
                errors={q: abs(v - x["clean"]) for q, v in x.items() if q != "clean"},
            )
        distance = (
            {k: float(v[t, s, j]) for k, v in lengths.items()} if available[t, s, j] else None
        )
        sequence.append(dict(start=t, mid=t + 0.5, displacement_px=distance, motion=motion))
    sample = dict(
        point=candidates[0],
        slot_index=s,
        frames=[start - 1, start, start + 2, start + 4, start + 5],
        boundaries=[start - 1, start + 4],
        mask=missing[:, s, j].astype(int).tolist(),
        pairs=sequence,
    )
    return result, sample


def choose_components(valid, point, occupied, graph):
    selected = np.zeros(ev.POINT_SHAPE, bool)
    selected[point] = True
    use = valid & ev.dependencies(selected, occupied, graph)
    indices = []
    for key in dict.fromkeys((*PRIORITY, *ev.LABELS)):
        k, g = divmod(ev.LABELS.index(key), 2)
        found = np.argwhere(use[k, 2 * g : 2 * g + 2].transpose(2, 1, 0))
        if len(found):
            node, t, c = found[0].tolist()
            indices.append((k, c + 2 * g, t, node))
        if len(indices) == 3:
            break
    return indices


def component(idx, clean, full, missing, ref, graph):
    k, c, t, node = idx
    stream = "JVBM"[k]
    frames = [t, t + 1 + c // 2] if k in (1, 3) else [t]
    dependencies = [node]
    if k in (2, 3):
        dependencies.append(graph["parent"][node])
    elif k == 0 and c >= 2:
        dependencies.append(graph["center"][node])
    source = clean["frames"]
    slots = clean["persons"]
    humans = []
    for f in frames:
        for dep in dict.fromkeys(dependencies):
            s, j = divmod(dep, 18)
            if j == 17:
                continue
            pos = f, s, j
            xy = full["fill_coordinates"][pos].tolist()
            humans.append(
                dict(
                    t=f,
                    frame=int(source[f]),
                    slot=int(slots[s]),
                    slot_index=s,
                    joint=j,
                    artificial=bool(missing[pos]),
                    remaining=bool(full["fill_M_remain"][pos]),
                    reference=clean["xy"][pos].tolist(),
                    xrep=xy,
                    model=xy if full["fill_post_valid"][pos] else [0.0, 0.0],
                )
            )
    ball = (
        [dict(t=f, frame=int(source[f]), xy=clean["ball"][10 + f].tolist()) for f in frames]
        if node % 18 == 17
        else []
    )
    value = float(ref[idx])
    a, b = (float(full[name][(*idx, 0)]) for name in ("pre", "post"))
    return dict(
        index=list(idx),
        label=ev.LABELS[2 * k + c // 2],
        stream=stream,
        channel=c,
        node=node,
        slot=int(slots[node // 18]),
        kind="ball" if ball else "joint",
        axis="xy"[c % 2],
        unit="rad" if k == 2 and c >= 2 else "px",
        window_frames=frames,
        source_frames=[int(source[f]) for f in frames],
        human=humans,
        ball=ball,
        clean=value,
        pre=a,
        post=b,
        ae_pre=abs(a - value),
        ae_post=abs(b - value),
        masked=True,
        changed=abs(a - b) > ev.TOL,
    )


def residual(poses, record, graph, saved, where):
    clean, control, full = (poses[k] for k in ("clean", "control", "full"))
    ref, seen, missing, remain, before, after = inputs(poses, record, graph, where)
    for key in (
        "fill_coordinates",
        "fill_M_remain",
        "fill_post_valid",
        "pre",
        "post",
        "dependencies",
    ):
        same(control[key], full[key], where + "/" + key)
    audit(control, before, remain, graph, where + "/关闭", False)
    need(not (missing & ~remain).any(), f"{where} 整窗人工缺失未保留")
    art = missing & remain
    valid = ev.eligible(art, clean["occupied"], graph, seen, clean["ball"][10:30])
    valid &= np.isfinite(ref) & np.isfinite(before) & np.isfinite(after)
    original = saved["figure19b"]
    ev.verify(
        original,
        dict(
            artificial_remaining_bits=ev.packed(art),
            eligible_bits=ev.packed(valid),
            reference_id=arrays_id({"clean": ref[..., None]}),
            persons=clean["persons"].tolist(),
            source_frames=clean["frames"].tolist(),
        ),
        where,
    )
    for precision in ("float64", "float32"):
        x, y = (
            (full["pre"], full["post"])
            if precision == "float64"
            else (control["features"], full["features"])
        )
        idx = np.argwhere(np.abs(x[..., 0].astype(float) - y[..., 0]) > ev.TOL).tolist()
        ev.verify(
            saved["precision"][precision],
            dict(pre=content(x), post=content(y), changed=idx, pre_invalid=[], post_invalid=[]),
            where + "/" + precision,
        )
    counts = {}
    for i, key in enumerate(ev.LABELS):
        k, g = divmod(i, 2)
        loc = k, slice(2 * g, 2 * g + 2)
        take = valid[loc]
        n = int(take.sum())
        a, b = (fsum(abs(x[loc][take] - ref[loc][take])) for x in (before, after))
        ev.verify(
            original["groups"][key],
            dict(
                count=n,
                sum_pre=a,
                sum_post=b,
                mae_pre=a / n if n else None,
                mae_post=b / n if n else None,
            ),
            where + "/" + key,
        )
        counts[key] = n
    points = sorted((int(clean["persons"][s]), j, t, s) for t, s, j in np.argwhere(art).tolist())
    selected = None
    excluded = []
    for slot, j, t, s in points:
        indices = choose_components(valid, (t, s, j), clean["occupied"], graph)
        if not indices:
            excluded.append([slot, j, t])
            continue
        components = [component(idx, clean, full, missing, ref, graph) for idx in indices]
        need(
            all(
                any((h["slot_index"], h["joint"], h["t"]) == (s, j, t) for h in row["human"])
                for row in components
            ),
            f"{where} 分量没有依赖所选点",
        )
        selected = dict(
            point=[slot, j, t],
            slot_index=s,
            frame=int(clean["frames"][t]),
            reference=clean["xy"][t, s, j].tolist(),
            xrep=full["fill_coordinates"][t, s, j].tolist(),
            components=components,
        )
        break
    need(
        (selected is not None) == bool(valid.any()) and fp(selected) == fp(original["candidate"]),
        f"{where} 候选或分量顺序错误",
    )
    return dict(
        group_counts=counts,
        artificial_remaining=len(points),
        eligible_bits=ev.packed(valid),
        artificial_remaining_bits=ev.packed(art),
        skipped_no_component=excluded,
    ), selected
