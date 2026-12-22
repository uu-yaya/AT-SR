"""图 D4 和表 D4(b)。从 P2 评分签收与合成检测数组复核，禁止隐式运行上游。"""

from collections import defaultdict
import json
from math import cos, sin, tau
import os
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from utils.io import need
from ..inputs.build import fingerprint as fp
from ..pad_contract import arrays, checked_bytes, key
from .presentation_archive import document, unique
from .presentation_amplitude_pairs import (
    compare_groups,
    fields,
    gap_index,
    percentage,
    same,
    series,
)

FIG = "amplitude-endpoints"
TAB = "endpoint-detection"
JOIN = "atsr.presentation.d4.v1"
AMPLITUDES = {
    "C8": 0.5,
    "C9": 0.75,
    "C3": 1.0,
    "C10": 1.25,
    "C11": 1.5,
    "C12": 1.75,
    "C4": 2.0,
}
LEVELS = {"A": list(AMPLITUDES), "B": ["C4", "C5", "C6"]}
STATES = ["undecidable", "nonpeak", "below_or_equal", "hit"]
SEEDS = [36, 4, 5]
# #58 合成评分签收中记录的实现与检测配置指纹。只比对记录，不导入或运行原评分。
IMPLEMENTATION = {
    "A": "b024e3973ad4a2dcbac033c001b2a830d930af233b08bf3f782ac1f63194681a",
    "B": "f7402f44eaade6d0e0351194f4a16ed345cbb1a24047e9986c55beec1b8eca3c",
}
DETECTOR = "30894f84201f95f37cd01427144eed00ee25f210a969a622a7253c0719572154"


def signed_report(branch, report, member_count):
    name = "1.4" + branch
    levels = LEVELS[branch]
    if report.get("experiment") != name:
        raise FileNotFoundError(f"D4 缺 {name} 的合成签收")
    fields(
        report,
        name,
        schema="atsr.pad.verify.v1",
        entry="atsr-score",
        ok=True,
        mode="Verify",
        scope="synthetic-Verify",
        formal=False,
        split="test",
        members="members.jsonl",
        conditions=levels,
        expected=member_count,
        actual=member_count,
        impact=name,
    )
    need(
        report.get("formal_eligible", False) is False
        and fp(report["implementation"]) == IMPLEMENTATION[branch],
        name + " 评分版本错误",
    )
    fields(report["basis"]["protocol"], name, seeds=SEEDS)
    fields(
        report["policy"],
        name,
        status="fixture_only",
        alpha=0.005,
        preset=0.005,
        unit="torso_length",
        threshold=1.330834063894972,
    )
    for k in ("calibration", "parameter", "policy_version", "training"):
        key(report["policy"][k])
    fields(report["result"], name, states=STATES)
    same(
        report["score_reasons"],
        dict(
            VALID=0,
            EMPTY_SLOT=1,
            INCOMPLETE_WINDOW=2,
            NONFINITE_INPUT=3,
            INVALID_SCALE=4,
            NONFINITE_SCORE=5,
        ),
        name + " 分数编码",
    )
    clips = member_count // len(levels)
    covered = []
    refs = {}
    for run in report["sources"]:
        own = run["conditions"]
        count = clips * len(own)
        fields(
            run,
            name,
            scope="synthetic-Verify",
            actual=count,
            expected=count,
            selected=count,
            purpose=name,
        )
        fields(
            run["config"],
            name,
            scope="synthetic-Verify",
            mode="Verify",
            split="test",
            purpose=name,
            conditions=own,
            schema="atsr.pad.baseline.v1",
        )
        need(fp(run["detector"]) == DETECTOR, name + " 检测器版本错误")
        fields(
            run["detector"]["parameters"], name, threshold=report["policy"]["threshold"]
        )
        covered.extend(own)
        for k in (
            "seal_sha256",
            "public_sha256",
            "private_sha256",
            "preparation_sha256",
            "selection_version",
        ):
            key(run[k])
        source = dict(
            batch_id=key(run["batch"]["id"]),
            batch_sha256=key(run["batch"]["sha256"]),
            batch_receipt=key(run["config"]["batch_sha256"]),
            selection_version=run["selection_version"],
        )
        same(source, refs.setdefault("batch", source), name + " 输入批次")
    same(sorted(covered), sorted(levels), name + " 条件清单")
    return refs["batch"]


def source_rows(branch, path, digest):
    run = document(path, digest)
    if run.get("experiment") != "1.4" + branch:
        raise FileNotFoundError("缺 1.4" + branch + " 评分签收")
    fields(run, branch, scope="synthetic-Verify", members="members.jsonl", formal=False)
    raw = checked_bytes(path.with_name("members.jsonl"), key(run["members_sha256"]))
    rows = [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()]
    levels = LEVELS[branch]
    batch = signed_report(branch, run, len(rows) * len(levels))
    roster = {}
    ids = []
    predictions = {}
    for row in rows:
        members = row["members"]
        same(sorted(members), sorted(levels), branch + " 逐片段条件")
        base = members["C4"]
        v, a, d = (base[k] for k in ("video", "anchor", "draw"))
        need(
            all(type(i) is int and i >= 0 for i in (v, a, d)) and 1 <= d <= 3,
            branch + " 物理片段错误",
        )
        sid = key(base["source_id"])
        loc = f"{branch}/{v}/{a}/{d}"
        ids.append((d, sid))
        same(roster.setdefault((v, a), sid), sid, loc + " 换源")
        key(row["off_id"])
        key(row["direction_id"])
        screens = row["screening"]
        need(
            type(screens) is list
            and len(screens) == 2
            and key(screens[0]) != key(screens[1]),
            loc + " 筛选身份错误",
        )
        need(type(row["ordered"]) is list, loc + " 有序点清单缺失")
        for c, m in members.items():
            token = fp(
                [["test", v, a, c, d], key(m["input_id"]), key(m["observable_id"])]
            )
            key(m["truth_id"])
            fields(
                m,
                loc,
                token=token,
                sample=base["sample"],
                split="test",
                video=v,
                anchor=a,
                condition=c,
                draw=d,
                seed=SEEDS[d - 1],
                source_id=sid,
                miss_id=screens[0] if c == "C5" else screens[1] if c == "C6" else None,
            )
            need(token not in predictions, loc + " 预测身份重复")
            predictions[token] = key(m["prediction"])
    need(
        roster
        and len(roster) == len(set(roster.values()))
        and ids == [(d, sid) for d in (1, 2, 3) for sid in sorted(roster.values())],
        branch + " 名册缺轮、错序或重复",
    )
    source = dict(
        report_sha256=digest,
        members_sha256=run["members_sha256"],
        predictions=predictions,
        batch=batch,
        implementation=run["implementation"],
        matrix=key(run["matrix"]),
        basis=run["basis"],
        policy={k: v for k, v in run["policy"].items() if k != "calibration_run"},
        detector=run["sources"][0]["detector"],
        seals=[s["seal_sha256"] for s in run["sources"]],
    )
    return run["result"], rows, source


def classify(scores, reasons, domain, gate):
    valid = domain and not any(reasons)
    peak = bool(valid and scores[0] < scores[1] >= scores[2])
    state = 0 if not valid else 1 if not peak else 2 if scores[1] <= gate else 3
    return state, bool(state == 1 and scores[1] > gate)


def check_member(folder, m, ordered, gate):
    token = m["token"]
    c = m["condition"]
    label = f"{c}/{m['draw']}/{m['video']}/{m['anchor']}"
    try:
        z = arrays(folder / (token + ".npz"), m["prediction"])
    except BadZipFile as err:
        raise ValueError(label + " 检测归档损坏") from err
    need(
        z["scheme"].item() == "B"
        and z["token"].item() == token
        and z["anchor"].item() == m["anchor"]
        and np.array_equal(z["frames"], np.arange(2, 18))
        and np.array_equal(z["joints"], np.arange(17))
        and np.array_equal(z["score_frames"], np.arange(1, 19))
        and np.array_equal(z["source_frames"], np.arange(20) + m["anchor"] - 10)
        and z["persons"].shape == (12,)
        and len(set(z["persons"])) == 12,
        label + " 预测身份或帧号错位",
    )
    for k, h in (
        ("observed", 20),
        ("explicit_missing", 20),
        ("detection_domain", 20),
        ("score_valid", 18),
        ("can", 16),
        ("peak", 16),
        ("alarm", 16),
    ):
        need(z[k].dtype == bool and z[k].shape == (h, 12, 17), f"{label}/{k} 布局错误")
    need(
        z["raw"].shape == (20, 12, 17, 2)
        and z["pre_score"].shape == (18, 12, 17)
        and z["score_reason"].shape == (18, 12, 17)
        and np.isin(z["score_reason"], np.arange(6)).all()
        and np.array_equal(z["score_valid"], z["score_reason"] == 0)
        and np.array_equal(z["score_valid"], np.isfinite(z["pre_score"])),
        label + " 分数与无效原因不符",
    )
    need(
        type(m["points"]) is list and len(m["points"]) == len(ordered),
        label + " 偏移点数不符",
    )
    positions = set()
    for i, (ref, stored) in enumerate(zip(ordered, m["points"], strict=True)):
        where = f"{label}/{i}"
        s, j, t = ref["point"]
        need(
            all(type(v) is int for v in (s, j, t))
            and 0 <= s < 12
            and 0 <= j < 17
            and 2 <= t <= 17
            and (s, j, t) not in positions
            and z["observed"][t, s, j],
            where + " 位置重复或越界",
        )
        positions.add((s, j, t))
        angle, scale = ref["angle"], ref["scale"]
        need(0 <= angle < tau and scale >= 5, where + " 角度或参考尺度错误")
        fields(
            ref,
            where,
            person=int(z["persons"][s]),
            frame=int(z["source_frames"][t]),
            unit=[cos(angle), sin(angle)],
        )
        distance = scale * AMPLITUDES.get(c, 2.0)
        xy = [
            float(a) + distance * u
            for a, u in zip(ref["reference"], ref["unit"], strict=True)
        ]
        same(xy, z["raw"][t, s, j].tolist(), where + " 偏移落点")
        sl = slice(t - 2, t + 1), s, j
        reasons = z["score_reason"][sl].tolist()
        scores = [
            float(v) if code == 0 else None
            for v, code in zip(z["pre_score"][sl], reasons, strict=True)
        ]
        dom = bool(z["detection_domain"][t, s, j])
        state, strict = classify(scores, reasons, dom, gate)
        same(
            [bool(z[k][t - 2, s, j]) for k in ("can", "peak", "alarm")],
            [state != 0, state >= 2, state == 3],
            where + " 可判定、峰值或报警错误",
        )
        fields(
            stored,
            where,
            xy=xy,
            score=scores[1],
            reasons=reasons,
            state=state,
            above_nonpeak=strict,
        )
        stored.update(scores=scores, domain=dom)
    hits = sum(p["state"] == 3 for p in m["points"])
    total = len(ordered)
    fields(
        m["metrics"]["rec"],
        label,
        numerator=hits,
        denominator=total,
        value=hits / total if total else None,
    )
    return z


def check_clips(rows, branch, folder, gate):
    grouped = defaultdict(list)
    for clip in rows:
        members = clip["members"]
        refs = clip["ordered"]
        base = check_member(folder, members["C4"], refs, gate)
        for c, m in members.items():
            z = base if c == "C4" else check_member(folder, m, refs, gate)
            where = f"{c}/{m['draw']}/{m['sample']}"
            need(np.array_equal(z["persons"], base["persons"]), where + " 槽位映射不符")
            if branch == "B":
                expected = gap_index(
                    z, base["observed"], [r["point"] for r in refs], where
                )
                same(m["gaps"], expected, where + " 缺口与端点回查")
            else:
                need(
                    np.array_equal(z["observed"], base["observed"]),
                    where + " 七档观测不符",
                )
            grouped[c, m["draw"]].extend(m["points"])
    return grouped


def round_counts(branch, result, grouped, clips):
    rounds = {}
    curves = []
    for c in LEVELS[branch]:
        rounds[c] = []
        fractions = []
        need(len(result["rounds"][c]) == 3, c + " 轮数不符")
        for d, seed in enumerate(SEEDS, 1):
            items = grouped[c, d]
            n = len(items)
            counts = [sum(p["state"] == k for p in items) for k in range(4)]
            rates = [v / n if n else None for v in counts]
            need(sum(counts) == n, c + " 四状态计数不完整")
            pct = [percentage(v, n) for v in counts]
            need(not n or sum(pct) == 100, c + " 比例合计错误")
            fractions.append(pct)
            row = dict(
                draw=d,
                seed=seed,
                clips=clips,
                total=n,
                counts=counts,
                rates=rates,
                rec=rates[-1],
                above_nonpeak=sum(p["above_nonpeak"] for p in items),
            )
            where = f"{c}/{d}"
            saved = result["rounds"][c][d - 1]
            fields(saved, where, **row)
            fields(
                saved["metrics"]["rec"],
                where,
                numerator=counts[-1],
                denominator=n,
                value=rates[-1],
            )
            rounds[c].append(row)
        if branch == "A":
            curves.append(
                dict(
                    condition=c,
                    multiplier=AMPLITUDES[c],
                    summary_pct=[series(v) for v in zip(*fractions, strict=True)],
                )
            )
    if branch == "A":
        fields(result, "七档图", partial=False, figure=curves)
    return rounds, curves


def sources(query, path, digest):
    doc = document(path, digest)
    needed = "AB" if query == FIG else "B"
    if doc.get("schema") != JOIN:
        if query == TAB and doc.get("experiment") == "1.4B":
            return {"B": (path, digest)}
        raise FileNotFoundError(
            "图 D4 需要 1.4A、1.4B 联合清单，表 D4(b) 需要完整 1.4B"
        )
    fields(doc, "D4 清单", scope="synthetic-Verify", mode="Verify", formal=False)
    need(
        doc.get("formal_eligible", False) is False
        and set(doc["sources"]) <= {"A", "B"},
        "D4 来源范围错误",
    )
    result = {}
    for branch in needed:
        if branch not in doc["sources"]:
            raise FileNotFoundError("D4 清单缺分支 " + branch)
        ref = doc["sources"][branch]
        loc = Path(ref["path"])
        need(
            set(ref) == {"path", "sha256"}
            and not loc.is_absolute()
            and ".." not in loc.parts
            and loc.name == "report.json"
            and loc.as_posix() == ref["path"],
            "D4 签收相对路径无效",
        )
        result[branch] = (path.parent / loc, key(ref["sha256"]))
    return result


def rebuild(query, receipt, digest, seal=None):
    need(query in (FIG, TAB), "未知 D4 项目")
    path = Path(os.path.abspath(receipt))
    folder = (
        Path(os.path.abspath(seal)) if seal is not None else path.parent / "predictions"
    )
    source = dict(receipt_sha256=digest, branches={})
    data = dict(
        schema="atsr.presentation.d4.detail.v1",
        query=query,
        scope="synthetic-Verify",
        formal=False,
        formal_eligible=False,
        source=source,
        states=STATES,
        seeds=SEEDS,
    )
    refs = sources(query, path, digest)
    loaded = {}
    for branch, (p, pin) in refs.items():
        result, rows, info = source_rows(branch, p, pin)
        source["branches"][branch] = info
        loaded[branch] = rows
        gate = info["policy"]["threshold"]
        grouped = check_clips(rows, branch, folder, gate)
        rounds, curves = round_counts(branch, result, grouped, len(rows) // 3)
        record = dict(clips=rows, rounds=rounds, conditions=LEVELS[branch])
        if branch == "A":
            record.update(curves=curves)
        else:
            record.update(comparisons=compare_groups(rows, result, gate, SEEDS))
        data[branch] = record
    if query == FIG:
        a, b = source["branches"].values()
        for k in ("batch", "matrix", "basis", "policy", "detector"):
            same(a[k], b[k], "A/B " + k)
        for x, y in zip(loaded["A"], loaded["B"], strict=True):
            for k in ("ordered", "off_id", "direction_id", "screening"):
                same(x[k], y[k], "A/B " + k)
            for k, v in x["members"]["C4"].items():
                same(v, y["members"]["C4"][k], "A/B 共用 C4 " + k)
    return data


def export(out, query, receipt, receipt_sha256, seal, binding):
    from utils.io import save, sha
    from .presentation_amplitude_plot import publish

    need(binding is None, "D4 不接受额外绑定")
    data = rebuild(query, receipt, receipt_sha256, seal)
    root = out / query
    root.mkdir()
    save(root / "detail.json", data)
    publish(root, data)
    source = data["source"]
    members = {
        token
        for section in source["branches"].values()
        for token in section["predictions"]
    }
    return dict(
        source=source,
        members=len(members),
        pieces=len(source["branches"]),
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(root.iterdir())},
        automatic="passed",
        template="not_run",
        printing="not_run",
    )
