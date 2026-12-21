"""图 19(b) 的候选与确定性排序。只按位置和依赖选取，不看偏差大小。"""

import numpy as np

from utils.io import need
from . import rmfm
from .rmfm_counts import LABELS, STREAMS

PRIORITY = ("J_relative", "V_1", "M_1")


def component(index, z, truth, data, clean):
    r, c, t, node = index
    stream = STREAMS[r]
    dep = rmfm.trace(stream, c, t, node)
    frames = z["source_frames"]
    persons = z["persons"]
    last = t + 1 + c // 2 if stream in "VM" else t
    times = [t] if last == t else [t, last]
    ref, pre, post = [float(a[(*index, 0)]) for a in (clean, data["pre"], data["post"])]
    human = []
    for f, s, j in dep["human"]:
        i = (f, s, j)
        human.append(
            dict(
                t=f,
                frame=int(frames[f]),
                slot=int(persons[s]),
                slot_index=s,
                joint=j,
                artificial=bool(truth["missing"][i]),
                remaining=bool(data["remaining"][i]),
                reference=truth["reference"][i].tolist(),
                xrep=data["xrep"][i].tolist(),
                model=data["human"][i].tolist(),
            )
        )
    return dict(
        index=list(index),
        label=LABELS[2 * r + c // 2],
        stream=stream,
        channel=c,
        node=node,
        slot=int(persons[node // 18]),
        kind="ball" if node % 18 == 17 else "joint",
        axis="xy"[c % 2],
        unit=dep["unit"],
        window_frames=times,
        source_frames=[int(frames[f]) for f in times],
        human=human,
        ball=[
            dict(t=f, frame=int(frames[f]), xy=data["ball"][f].tolist())
            for f in dep["ball"]
        ],
        clean=ref,
        pre=pre,
        post=post,
        ae_pre=abs(pre - ref),
        ae_post=abs(post - ref),
        masked=True,
        changed=abs(pre - post) > rmfm.TOL,
    )


def candidate(z, truth, data, clean, valid):
    if not valid.any():
        return None
    persons = z["persons"]
    # 按原槽位排序，节点索引仍是原图的列号。只取实际读到此点的标量。
    points = sorted(
        (int(persons[s]), j, t, s)
        for t, s, j in np.argwhere(data["remaining"] & truth["missing"]).tolist()
    )
    for slot, j, t, s in points:
        one = np.zeros_like(data["remaining"])
        one[t, s, j] = True
        eligible = valid & rmfm.dependencies(one, data["occupied"])
        if not eligible.any():
            continue
        rows = []
        for label in dict.fromkeys((*PRIORITY, *LABELS)):
            r, g = divmod(LABELS.index(label), 2)
            # 节点在同一槽位内按 0–17 排列，球在最后。
            loc = np.argwhere(eligible[r, g * 2 : g * 2 + 2].transpose(2, 1, 0))
            if not len(loc):
                continue
            node, start, c = loc[0].tolist()
            row = component((r, c + 2 * g, start, node), z, truth, data, clean)
            need(
                any(
                    (h["slot_index"], h["joint"], h["t"]) == (s, j, t)
                    for h in row["human"]
                ),
                "Figure component misses selected joint",
            )
            rows.append(row)
            if len(rows) == 3:
                break
        return dict(
            point=[slot, j, t],
            slot_index=s,
            frame=int(z["source_frames"][t]),
            reference=truth["reference"][t, s, j].tolist(),
            xrep=data["xrep"][t, s, j].tolist(),
            components=rows,
        )
    raise ValueError("Eligible component without an artificial residual")


def figure(members):
    ordered = sorted(
        (m for m in members if m["condition"] == "C14"),
        key=lambda m: (m["draw"], m["video"], m["anchor"]),
    )
    eligible = [
        dict(draw=m["draw"], video=m["video"], anchor=m["anchor"], token=m["token"])
        for m in ordered
        if m["bias"]["candidate"] is not None
    ]
    if not eligible:
        return dict(
            candidates=[],
            selected=None,
            reason="no_evaluable_component" if ordered else "C14_not_requested",
        )
    first = eligible[0]
    m = next(m for m in ordered if m["token"] == first["token"])
    return dict(
        candidates=eligible, selected=dict(first, **m["bias"]["candidate"]), reason=None
    )
