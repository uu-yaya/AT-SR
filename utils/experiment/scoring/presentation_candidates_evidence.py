"""D5 只读证据。先核独立评分签收，显式指定 prepared.json 时再核三路候选的封存。"""

from pathlib import Path
from math import isfinite, isclose
import numpy as np

from utils.io import need
from ..inputs.build import fingerprint as fp
from ..pad_contract import arrays, key
from .presentation_archive import document

ERRORS = "interpolation-errors"
EXAMPLES = "interpolation-examples"
METHODS = ("O0", "O2", "O-FB")
LIMIT = 6
SCHEMA = "atsr.sor.stage.v1"
VERSION = "b18b15a2e9cc39e9a6a0ceaf02a5a7a232c6bdf5c9e135fd027bc8e7534856e3"
PAD = "30894f84201f95f37cd01427144eed00ee25f210a969a622a7253c0719572154"
PREP = "87d52127c88f84f918ffa9f67e48d1b6a90822afcbc6b603e5520640ce404f91"


def verify(obj, where, **expected):
    for name, v in expected.items():
        need(name in obj and fp(obj[name]) == fp(v), f"{where}/{name} 缺失或不符")


def receipt(path, digest):
    r = document(path, digest)
    verify(
        r,
        "P3",
        entry="atsr-score",
        mode="Verify",
        scope="synthetic-Verify",
        formal=False,
        ok=True,
        schema=SCHEMA,
        stage="offsets",
        implementation="c90b4f34765d120c426eb006f4577539475f963aeeb2bcf386f11f5f1af69b8b",
        binding_sha256="3e4f8a943bd5a0da4507e04466512fe401144fda238d2cd679cd3fee8284dbf8",
        measure_sha256="c0b74b5eb6aa4c5bd4723626517a07bc2b3fc7f6a02f29a0111dd46c13319b17",
        references_sha256="495025d846bde66d4e6eb0e0d9239e53af22dab92c19854706a6a47ad375fc38",
    )
    cfg = r["config"]
    verify(
        cfg,
        "P3 配置",
        schema="atsr.sor.verify.v1",
        mode="Verify",
        scope=r["scope"],
        split="test",
        purpose="2.1",
    )
    need(
        r.get("formal_eligible", False) is False
        and sorted(cfg["conditions"]) in (["C4", "C5", "C6"], ["C5", "C6"]),
        "条件不齐或版本错误",
    )
    s = r["source"]
    verify(
        s,
        "来源",
        matrix="d3e30b6ca93040f7aa83c37fc4df7b4698a7b5226e9d45fc447b2318996d9039",
        weights=None,
    )
    for pin in (
        s["batch"]["id"],
        s["batch"]["sha256"],
        s["pad_seal"],
        r["public"],
        r["config_sha256"],
    ):
        key(pin)
    need(
        set(r["seals"]) == set(METHODS)
        and len({key(x["sha256"]) for x in r["seals"].values()}) == 3,
        "三路封存缺件或重复",
    )
    need(Path(r["details"]).name == "clips.json", "明细名称错误")
    clips = document(Path(path).with_name("clips.json"), r["details_sha256"])
    verify(r, "明细", actual=len(clips))
    order = [(c, d) for c in sorted(cfg["conditions"]) for d in (1, 2, 3)]
    groups = s["groups"]
    need(
        [(g["condition"], g["draw"]) for g in groups] == order
        and len({key(g["group"]) for g in groups}) == len(groups)
        and len({key(row["member"]["token"]) for row in clips}) == len(clips)
        and len(clips) > 0
        and len(clips) % len(groups) == 0,
        "条件轮次、组号或成员数错误",
    )
    n = len(clips) // len(groups)
    roster = [
        (m["video"], m["anchor"], key(m["source_id"])) for m in (z["member"] for z in clips[:n])
    ]
    need(roster == sorted(roster) and len(set(p[:2] for p in roster)) == n, "原始片段乱序或重复")
    seeds = {}
    for i, g in enumerate(sorted(groups, key=lambda x: x["group"])):
        for j, (v, a, source) in enumerate(roster):
            row = clips[i * n + j]
            m = row["member"]
            verify(
                m,
                m["token"],
                video=v,
                anchor=a,
                source_id=source,
                condition=g["condition"],
                draw=g["draw"],
            )
            seed = m["seed"]
            need(
                type(seed) is int and seed >= 0 and seeds.setdefault(g["draw"], seed) == seed,
                "同轮种子不符",
            )
            key(m["input_id"])
            key(m["truth_id"])
            need(set(row["methods"]) == set(METHODS), "评分方案缺失")
    need(len(set(seeds.values())) == 3, "三轮种子重复")
    return r, clips


def unseal(path, r, clips):
    path = Path(path).absolute()
    base = path.parent
    need(path.name == "prepared.json", "--seal 需指向同批 prepared.json")
    n = r["actual"]
    folders = {}
    rows = {}
    common = None
    for method in METHODS:
        info = r["seals"][method]
        leaf = Path(info["run"]).name
        need(leaf not in ("", ".", ".."), "运行目录无效")
        folder = base / "runs" / leaf
        seal = document(folder / "predictions_frozen.json", info["sha256"])
        verify(
            seal,
            method,
            entry="atsr-predict",
            schema=SCHEMA,
            mode="Verify",
            ok=True,
            stage="offsets",
            method=method,
            actual=n,
            expected=n,
            run=leaf,
            public=r["public"],
        )
        need(fp(seal["version"]) == VERSION and fp(seal["detector"]) == PAD, method + " 版本不符")
        prep = document(path, seal["preparation_sha256"])
        verify(prep, "预备", public=r["public"], detector=seal["detector"], implementation=PREP)
        predictions = document(folder / "predictions.json", seal["sha256"])
        reg = []
        for row, clip in zip(predictions, clips, strict=True):
            token = clip["member"]["token"]
            verify(row, method, token=token)
            key(row["result"])
            reg.append({k: row[k] for k in ("position", "token", "sha256", "group")})
        if common is None:
            common = reg
        need(common == reg, "跨方案成员次序或输入不同")
        rows[method] = predictions
        folders[method] = folder
    groups = []
    for g in sorted(r["source"]["groups"], key=lambda x: x["group"]):
        entries = [
            dict(position=x["position"], token=x["token"], sha256=x["sha256"])
            for x in common
            if x["group"] == g["group"]
        ]
        count = len(entries)
        need(
            count * len(r["source"]["groups"]) == n
            and [x["position"] for x in entries] == list(range(count))
            and fp(entries) == g["group"],
            "组成员名册或位置不符",
        )
        groups.append(dict(group=g["group"], expected=count, members=entries))
    need(
        [x["group"] for x in common] == [g["group"] for g in groups for _ in g["members"]]
        and fp(dict(schema="atsr.sor.public.v1", mode="Verify", groups=groups)) == r["public"],
        "公开登记摘要或组顺序不符",
    )
    return base / "public", folders, rows


def references(track, alarms, t):
    good = [i for i, pt in enumerate(track) if pt is not None and i not in alarms]
    return max((f for f in good if f < t), default=-1), min((f for f in good if f > t), default=-1)


def classify(left, right, adjacent, independent, endpoint):
    if min(left, right) < 0:
        return "no_side"
    if right - left > LIMIT:
        return "fallback" if adjacent else "failed"
    if not adjacent or not independent:
        return "failed"
    return "endpoint" if endpoint else "other"


def point(m, pt):
    token = m["token"]
    v, a, slot, j, t = pt["key"]
    verify(pt, token, token=token)
    need(
        [v, a] == [m["video"], m["anchor"]]
        and 0 <= slot < 12
        and 0 <= j < 17
        and 2 <= t <= 17
        and type(pt["scale"]) in (float, int)
        and isfinite(pt["scale"])
        and pt["scale"] > 0,
        token + " 偏移位置或尺度不符",
    )
    errors = pt["errors"]
    need(
        set(errors) == set(METHODS)
        and all(type(x) in (float, int) and isfinite(x) and x >= 0 for x in errors.values()),
        token + " 误差无效",
    )
    prev, ind, fb = (errors[k] for k in METHODS)
    g = pt["group"]
    if g == "missed":
        need(prev == ind == fb and "alarm_index" not in pt, token + " 漏检被修改")
        return
    need(type(pt["alarm_index"]) is int and pt["alarm_index"] >= 0, token + " 报警索引错误")
    left, right = pt["left"], pt["right"]
    span = right - left if left >= 0 and right >= 0 else None
    need(
        (left == -1 or 0 <= left < t) and (right == -1 or t < right < 20) and span == pt["span"],
        token + " 独立参考帧错误",
    )
    need(fb == (prev if g == "fallback" else ind), token + " 回退集合外的结果变化或回退结果错误")
    if g == "failed":
        need(span is not None and "delta" not in pt, token + " 失败位置错误")
        return
    deps = pt.get("dependencies", [])
    need(g == classify(left, right, True, True, bool(deps)), token + " 端点、缺侧或回退分组错误")
    if g == "no_side":
        need("delta" not in pt, token + " 缺侧计入回退")
    elif g == "fallback":
        verify(pt, token, delta=fb - ind)
    else:
        verify(pt, token, delta=ind - prev)
        need(
            isfinite(pt["candidate_distance"])
            and pt["candidate_distance"] >= 0
            and len({x["frame"] for x in deps}) == len(deps)
            and all(
                abs(x["frame"] - t) == 1 and x["origin"] in ("native", "artificial") for x in deps
            ),
            token + " 实际填补端点证据错误",
        )


def read_clip(bundle, i, clip):
    public, folders, rows = bundle
    m = clip["member"]
    token = m["token"]
    name = token + ".npz"
    z = arrays(public / name, rows["O0"][i]["sha256"])
    need(
        z["token"].item() == token
        and z["scheme"].item() == "B"
        and int(z["anchor"]) == m["anchor"]
        and np.array_equal(z["source_frames"], m["anchor"] + np.arange(20) - 10)
        and np.array_equal(z["joints"], np.arange(17))
        and len(set(z["persons"])) == 12,
        token + " PAD 成员不符",
    )
    alarm = np.zeros_like(z["observed"])
    alarm[2:18] = z["alarm"]
    want = np.argwhere(alarm)
    runs = {}
    for method in METHODS:
        out = arrays(folders[method] / name, rows[method][i]["result"])
        need(
            out["token"].item() == token
            and out["method"].item() == method
            and np.array_equal(out["idx"][:, 1:], want)
            and not out["idx"][:, 0].any()
            and np.array_equal(out["observed"], z["observed"])
            and np.array_equal(out["observed_xy"], z["raw"][alarm]),
            token + " 方案或报警位置错误",
        )
        runs[method] = out
    slots = {int(s): k for k, s in enumerate(z["persons"])}
    inspected = []
    for pt in clip["points"]:
        _, _, slot, j, t = pt["key"]
        p = slots[slot]
        loc = t, p, j
        need(
            z["observed"][loc] and bool(alarm[loc]) == (pt["group"] != "missed"),
            token + " 偏移标记与报警不符",
        )
        if pt["group"] == "missed":
            need(
                all(np.array_equal(o["after_offsets"][loc], z["raw"][loc]) for o in runs.values()),
                token + " 未报警时发生修改",
            )
            continue
        at = pt["alarm_index"]
        need(at < len(want) and tuple(want[at]) == loc, token + " 报警索引错位")
        track = [
            v.tolist() if ok else None
            for v, ok in zip(z["raw"][:, p, j], z["observed"][:, p, j], strict=True)
        ]
        alarms = np.flatnonzero(alarm[:, p, j]).tolist()
        left, right = references(track, alarms, t)
        verify(pt, token, left=left, right=right)
        used = [
            q
            for q in (t - 1, t + 1)
            if z["filled"][q, p, j] and t in (z["left_frame"][q, p, j], z["right_frame"][q, p, j])
        ]
        adjacent = bool(runs["O0"]["available"][at])
        independent = bool(runs["O2"]["available"][at])
        g = classify(left, right, adjacent, independent, bool(used))
        need(
            pt["group"] == g and bool(runs["O-FB"]["fallback_used"][at]) == (g == "fallback"),
            token + " 封存分组错误",
        )
        if g in ("endpoint", "other"):
            need(
                used == [d["frame"] for d in pt["dependencies"]]
                and pt["candidate_distance"]
                == float(
                    np.linalg.norm(
                        runs["O2"]["after_offsets"][loc] - runs["O0"]["after_offsets"][loc]
                    )
                ),
                token + " 端点记录不符",
            )
        for method, out in runs.items():
            if method != "O0":
                need(
                    (int(out["left"][at]), int(out["right"][at])) == (left, right),
                    token + " 独立参考不符",
                )
            valid = bool(out["available"][at])
            src = int(out["source"][at])
            expected = (
                0
                if not valid
                else 1
                if method == "O0"
                else 4
                if method == "O-FB" and g == "fallback"
                else 3
            )
            need(src == expected and bool(out["accepted"][loc]) == valid, token + " 实际来源错误")
            if not valid:
                need(
                    np.array_equal(out["after_offsets"][loc], z["raw"][loc]),
                    token + " 失败未保留输入",
                )
                continue
            frames = [left, right] if src == 3 else [t - 1, t + 1]
            xy = (z["raw"] if src == 3 else z["temporary"])[frames, p, j].astype(float)
            candidate = (
                xy[0] + (t - left) / (right - left) * (xy[1] - xy[0])
                if src == 3
                else (xy[0] + xy[1]) * 0.5
            )
            need(
                out["ref_frames"][at].tolist() == frames
                and np.array_equal(out["ref_xy"][at], xy)
                and np.array_equal(out["candidate_xy"][at], candidate)
                and np.array_equal(out["after_offsets"][loc], candidate),
                token + " 参考坐标、候选或改后坐标不符",
            )
        inspected.append(
            dict(
                index=at,
                key=pt["key"],
                group=g,
                used=used,
                left=left,
                right=right,
                xy={k: o["after_offsets"][loc].tolist() for k, o in runs.items()},
            )
        )
    return z, runs, inspected


def check_case(pt, case, draw, extra):
    token = pt["token"]
    verify(case, token, draw=draw, **pt)
    _, anchor, slot, j, t = pt["key"]
    raw, filled, original = (case[k] for k in ("raw", "filled", "original"))
    need(
        len(raw) == len(filled) == len(original) == 20
        and case["frames"] == list(range(anchor - 10, anchor + 10))
        and all(a is None or b is None for a, b in zip(raw, filled, strict=True))
        and all(
            len(p) == 2 and all(isfinite(v) for v in p)
            for seq in (raw, filled, original)
            for p in seq
            if p is not None
        ),
        token + " 案例轨迹不符",
    )
    left, right = pt["left"], pt["right"]
    temporary = [x if x is not None else y for x, y in zip(raw, filled, strict=True)]
    need(
        all(seq[t] is not None for seq in (original, raw))
        and raw[left] is not None
        and raw[right] is not None,
        token + " 案例参考缺件",
    )
    if extra is not None:
        z, runs = extra
        p = int(np.flatnonzero(z["persons"] == slot).item())
        for k, field, mask in (("raw", "raw", "observed"), ("filled", "temporary", "filled")):
            verify(
                case,
                token,
                **{
                    k: [
                        v.tolist() if ok else None
                        for v, ok in zip(z[field][:, p, j], z[mask][:, p, j], strict=True)
                    ]
                },
            )
        for method, out in runs.items():
            i = pt["alarm_index"]
            verify(
                case["methods"][method],
                token,
                source=int(out["source"][i]),
                ref_frames=out["ref_frames"][i].tolist(),
                xoff=out["after_offsets"][t, p, j].tolist(),
                candidate=out["candidate_xy"][i].tolist() if out["available"][i] else None,
            )
    for d in pt.get("dependencies", []):
        f = d["frame"]
        need(
            filled[f] is not None and (original[f] is None) == (d["origin"] == "native"),
            token + " 端点来源错误",
        )
    values = [np.asarray(temporary[f], float) for f in (t - 1, t + 1)]
    adjacent = (values[0] + values[1]) * 0.5
    direct = np.array(raw[left]) + (t - left) / (right - left) * (
        np.array(raw[right]) - np.array(raw[left])
    )
    for method, src in zip(
        METHODS, (1, 3, 3) if pt["group"] == "endpoint" else (1, 0, 4), strict=True
    ):
        xy = direct if src == 3 else adjacent if src else np.array(raw[t])
        verify(
            case["methods"][method],
            token,
            source=src,
            candidate=xy.tolist() if src else None,
            xoff=xy.tolist(),
            ref_frames=[left, right] if src == 3 else [t - 1, t + 1] if src else [-1, -1],
        )
        need(
            isclose(
                float(np.linalg.norm(xy - np.array(original[t]))) / pt["scale"],
                pt["errors"][method],
                abs_tol=1e-14,
                rel_tol=1e-12,
            ),
            token + " 示例误差不符",
        )
    return dict(case=case, temporary=temporary, adjacent=[t - 1, t + 1], independent=[left, right])
