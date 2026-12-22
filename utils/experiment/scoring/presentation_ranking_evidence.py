"""按独立评分针解封 P3 排序与结构证据档案，不调用预测或评分流程。"""

import os
from math import fsum, isfinite
from pathlib import Path

import numpy as np
from utils.io import need
from utils.readers.anatomy import COCO, torso_scales
from ..inputs.build import fingerprint as fp
from ..pad_contract import arrays, arrays_id, key
from .presentation_archive import document

RANK = ["C3", "C4", "C5", "C6", "C7"]
GATE = ["C0", "C4", "C5", "C6"]
LIMIT = 0.18359375
EPS = 1e-6
SCHEMA = "atsr.sor.stage.v1"
JOINT = "atsr.presentation.d6.v1"
VERIFY = dict(mode="Verify", scope="synthetic-Verify")
VERSIONS = {
    "BLCE": "5918aaa349287073839b594d10e65e8fd6dc606125a7bd19b279f4f34a137b28",
    "full": "a08af45e25fc1fbfdf4073d528a8b3c132088abb6e60ab9fb3a45bdc40ab7c0e",
    "limb": "31f0ab8ab33f55bb61c32dd177b899134eb437fe37ade4ee1197064a3be58b14",
}
DETECTOR = "30894f84201f95f37cd01427144eed00ee25f210a969a622a7253c0719572154"
SCORER = "5eef11a168256ac03bb3be022ad6c23776c76ebf9a75e41349d3f04ba4292bd0"


def verify(row, where, **expected):
    for k, v in expected.items():
        need(k in row and fp(row[k]) == fp(v), f"{where}/{k} 缺失或内容不符")


def joint(path, digest):
    doc = document(path, digest)
    if doc["schema"] == SCHEMA:
        raise FileNotFoundError("图 D6 需同时提供 ranking 与 D8 联合清单")
    verify(doc, "图 D6", schema=JOINT, entry="atsr-score", formal=False, **VERIFY)
    need(
        set(doc) == {"entry", "mode", "scope", "schema", "formal", "sources"}
        and set(doc["sources"]) == {"rank", "D8"},
        "D6 需要两侧独立签收",
    )
    entries = []
    for k in ("rank", "D8"):
        src = doc["sources"][k]
        p = Path(src["path"])
        need(
            set(src) == {"path", "sha256"}
            and not p.is_absolute()
            and ".." not in p.parts
            and p.as_posix() == src["path"],
            "非法联合路径",
        )
        entries.append((Path(path).parent / p, key(src["sha256"])))
    return entries


def category(gain):
    need(isfinite(gain), "候选收益非有限")
    return "beneficial" if gain > EPS else "harmful" if gain < -EPS else "neutral"


def roster(r, clips, conditions):
    groups = r["source"]["groups"]
    order = [(c, d) for c in conditions for d in ([None] if c == "C0" else [1, 2, 3])]
    need(
        [(g["condition"], g["draw"]) for g in groups] == order
        and len({key(g["group"]) for g in groups}) == len(order),
        "条件轮次不全或调序",
    )
    n, rem = divmod(len(clips), len(groups))
    ids = [(m["video"], m["anchor"], key(m["source_id"])) for m in clips[:n]]
    need(
        n
        and not rem
        and ids == sorted(ids)
        and len({t[:2] for t in ids}) == n
        and len({key(m["token"]) for m in clips}) == len(clips),
        "成员重复或不齐",
    )
    seeds = {}
    for i, g in enumerate(sorted(groups, key=lambda x: x["group"])):
        for j, (v, a, s) in enumerate(ids):
            m = clips[i * n + j]
            verify(m, m["token"], video=v, anchor=a, source_id=s, **g)
            seed = m["seed"]
            need(
                seed is None
                if g["draw"] is None
                else type(seed) is int and seeds.setdefault(g["draw"], seed) == seed,
                "同轮种子不符",
            )
    need(len(set(seeds.values())) == 3, "三轮种子不独立")


def unseal(base, r, clips):
    runs = {}
    register = None
    for method, info in r["seals"].items():
        name = Path(info["run"]).name
        need(name not in ("", ".", ".."), "封存名称错误")
        folder = base / "runs" / name
        seal = document(folder / "predictions_frozen.json", info["sha256"])
        rank = method == "BLCE"
        verify(
            seal,
            method,
            schema=SCHEMA,
            stage="blce" if rank else "gate",
            method="BLCE" if rank else "O-FB",
            mode="Verify",
            entry="atsr-predict",
            ok=True,
            actual=len(clips),
            expected=len(clips),
            run=name,
            public=r["public"],
        )
        need(
            fp(seal["detector"]) == DETECTOR and fp(seal["version"]) == VERSIONS[method],
            method + " 检测器或候选版本不符",
        )
        prep = document(base / "prepared.json", seal["preparation_sha256"])
        verify(prep, "准备回执", public=r["public"], detector=seal["detector"])
        rows = document(folder / "predictions.json", seal["sha256"])
        current = []
        for pred, m in zip(rows, clips, strict=True):
            verify(pred, method, token=m["token"], group=m["group"])
            current.append({k: pred[k] for k in ("token", "group", "position", "sha256")})
        if register is None:
            register = current
        need(register == current, method + " 两组成员或轨迹不齐")
        runs[method] = (folder, rows)
    public = []
    for group in sorted(r["source"]["groups"], key=lambda x: x["group"]):
        items = [
            dict(position=z["position"], token=z["token"], sha256=key(z["sha256"]))
            for z in register
            if z["group"] == group["group"]
        ]
        need(
            [m["position"] for m in items] == list(range(len(items)))
            and fp(items) == group["group"],
            "组内次序或身份不符",
        )
        public.append(dict(group=group["group"], expected=len(items), members=items))
    need(
        fp(dict(schema=prep.get("schema", "atsr.sor.public.v1"), mode="Verify", groups=public))
        == r["public"],
        "公开成员登记摘要错误",
    )
    return runs


def read(path, digest, binding, rank, *, seal=None, density=False):
    path = Path(os.path.abspath(path))
    r = document(path, digest)
    stage = "ranking" if rank else "gate"
    verify(
        r, stage, entry="atsr-score", schema=SCHEMA, stage=stage, formal=False, ok=True, **VERIFY
    )
    need(
        r.get("formal_eligible", False) is False and fp(r["implementation"]) == SCORER,
        "评分版本错误",
    )
    verify(
        r["config"],
        stage,
        split="test",
        purpose="2.2A" if rank else "2.2B",
        schema="atsr.sor.verify.v1",
        **VERIFY,
    )
    conditions = RANK if rank else GATE
    if rank and density:
        conditions = [c for c in RANK if c in r["config"]["conditions"]]
        if "C5" not in conditions:
            raise FileNotFoundError("尚缺 C5 三轮，不能启用替补")
    need(
        sorted(r["config"]["conditions"]) == conditions
        and set(r["seals"]) == ({"BLCE"} if rank else {"full", "limb"}),
        "缺少完整条件或对应方案",
    )
    if not rank:
        verify(r["report"], "D8", methods=["limb", "full"])
        verify(
            r["policies"],
            "策略",
            limb=dict(method="G2", fallback="F1", no_virtual="F1", threshold=LIMIT),
            full=dict(method="G2", fallback="F3", no_virtual="F1", threshold=LIMIT),
        )
    clips = document(path.with_name("clips.json"), r["details_sha256"])
    verify(r, stage, actual=len(clips))
    roster(r, clips, conditions)
    base = path.parents[2]
    if seal is not None:
        prep = Path(os.path.abspath(seal))
        need(prep.name == "prepared.json", "--seal 必须指向 prepared.json")
        base = prep.parent
    runs = unseal(base, r, clips)
    if binding is None:
        raise FileNotFoundError("需要 --binding 指定 P0 合成批次文件")
    src = r["source"]
    batch = document(binding, src["batch"]["sha256"])
    verify(batch, "合成批次", formal=False, scope=VERIFY["scope"], split="test")
    need(fp(batch) == src["batch"]["id"] and src["weights"] is None, "批次身份或来源不符")
    inputs = {i["input_id"]: i for i in batch["inputs"]}
    need(len(inputs) == len(batch["inputs"]), "批次内重复身份")
    scenes = {}
    indexes = []
    for i, m in enumerate(clips):
        t = m["token"]
        row = inputs[m["input_id"]]
        verify(
            row,
            t,
            synthetic=True,
            split="test",
            **{
                k: m[k]
                for k in ("source_id", "condition", "video", "anchor", "truth_id", "draw", "seed")
            },
        )
        need(
            t
            == fp(
                [
                    ["test", m["video"], m["anchor"], m["condition"], m["draw"]],
                    m["input_id"],
                    row["observable_id"],
                ]
            ),
            t + " 身份错配",
        )
        loc = Path(row["evaluation_only"])
        need(
            not loc.is_absolute()
            and ".." not in loc.parts
            and loc.parts[0] == "Verify"
            and loc.parent.name == "evaluation_only",
            t + " 评分目录无效",
        )
        truth = arrays(Path(os.path.abspath(binding)).parents[2] / loc, row["files"]["truth"])
        need(arrays_id(truth) == m["truth_id"], t + " 参照身份错配")
        name = t + ".npz"
        pad = next(iter(runs.values()))[1][i]["sha256"]
        z = arrays(base / "public" / name, pad)
        off = truth["offset"]
        need(
            z["token"].item() == t
            and z["scheme"].item() == "B"
            and int(z["anchor"]) == m["anchor"]
            and np.array_equal(z["source_frames"], m["anchor"] + np.arange(20) - 10)
            and np.array_equal(z["joints"], np.arange(17))
            and len(set(z["persons"])) == 12
            and np.array_equal(
                z["observed"], truth["reference_observed"] & ~truth["missing"] & ~z["nonfinite"]
            )
            and not (off & ~z["observed"]).any(),
            t + " 公共观察与评分范围不符",
        )
        scales, _ = torso_scales(truth["reference"], truth["reference_observed"], COCO)
        selected = scales[np.nonzero(off)[1]]
        need(np.isfinite(selected).all() and (selected > 0).all(), t + " 缺少归一化尺度")
        values = {
            method: arrays(folder / name, rows[i]["result"])
            for method, (folder, rows) in runs.items()
        }
        indexes.append(
            dict(
                token=t,
                pad=pad,
                truth=row["files"]["truth"],
                results={method: rows[i]["result"] for method, (_, rows) in runs.items()},
            )
        )
        alarm = np.zeros_like(z["observed"])
        alarm[2:18] = z["alarm"]
        for method, d in values.items():
            need(
                d["token"].item() == t
                and d["method"].item() == ("BLCE" if rank else "O-FB")
                and not d["idx"][:, 0].any()
                and np.array_equal(d["idx"][:, 1:], np.argwhere(alarm))
                and np.array_equal(d["observed_xy"], z["raw"][alarm])
                and np.array_equal(d["score"], z["score"][z["alarm"]]),
                t + " 报警或分数错配",
            )
        if rank:
            scenes[t] = points(m, z, truth, scales, values["BLCE"])
        else:
            verify(m, t, pad_sha256=pad)
            decisions(m, z, truth, scales, values, alarm)
    source = dict(
        receipt=digest,
        details=r["details_sha256"],
        public=r["public"],
        batch=src["batch"]["sha256"],
        pad=src["pad_seal"],
        seals={k: v["sha256"] for k, v in r["seals"].items()},
        scorer=fp(r["implementation"]),
        versions={k: VERSIONS[k] for k in runs},
    )
    return r["report"], dict(source=source, clips=clips, checks=indexes), scenes


def key_at(m, z, t, p, j):
    return [m["video"], m["anchor"], int(z["persons"][p]), int(j), int(t)]


def gain(d, truth, scales, i):
    t, p, j = d["idx"][i, 1:]
    ref = truth["reference"][t, p, j]
    raw, candidate = d["observed_xy"][i], d["candidate_xy"][i]
    before, after = np.linalg.norm(np.stack([raw, candidate]) - ref, axis=-1) / scales[p]
    g = float(before - after)
    return dict(
        scale=float(scales[p]),
        input_error=float(before),
        candidate_error=float(after),
        gain=g,
        category=category(g),
    )


def points(m, z, truth, scales, d):
    loc = tuple(d["idx"][:, 1:].T)
    hit = truth["offset"][loc]
    use = hit & d["available"]
    finite = d["used"].any(1)
    need(
        d["available"].dtype == bool
        and np.array_equal(finite, d["evidence_status"] == "finite")
        and np.array_equal(d["available"] & ~finite, d["evidence_status"] == "no_evidence"),
        m["token"] + " 证据掩码不符",
    )
    rows = []
    scenes = {}
    for index in np.flatnonzero(use & finite):
        i = int(index)
        t, p, j = d["idx"][i, 1:]
        score = {k: float(d["score" if k == "pad" else k][i]) for k in ("pad", "ext", "abs")}
        need(all(map(isfinite, score.values())), "共同集合有非有限分数")
        rows.append(
            dict(
                token=m["token"],
                condition=m["condition"],
                draw=m["draw"],
                alarm_index=i,
                key=key_at(m, z, t, p, j),
                **gain(d, truth, scales, i),
                **score,
            )
        )
        scenes[i] = dict(
            frame=int(t),
            slot=int(p),
            joint=int(j),
            original=truth["reference"][t, p, j].tolist(),
            input=z["raw"][t, p, j].tolist(),
            candidate=d["candidate_xy"][i].tolist(),
            context=[
                xy.tolist() if yes else None
                for xy, yes in zip(z["raw"][t, p], z["observed"][t, p], strict=True)
            ],
        )
    total = int(truth["offset"].sum())
    verify(
        m,
        m["token"],
        points=rows,
        offsets=total,
        missed=total - int(hit.sum()),
        no_candidate=int((hit & ~use).sum()),
        no_evidence=int((use & ~finite).sum()),
    )
    return scenes


def accepted(valid, evidence, score):
    return valid & (~evidence | (score > LIMIT))


def decisions(m, z, truth, scales, values, alarm):
    a, b = values["limb"], values["full"]
    token = m["token"]
    for k in ("available", "used", "candidate_xy", "ext", "abs"):
        need(np.array_equal(a[k], b[k], equal_nan=True), token + " 两侧候选或证据不同")
    valid = b["available"]
    limb = valid & b["used"][:, :2].any(1)
    added = valid & ~limb & b["used"][:, 2]
    no = valid & ~(limb | added)
    loc = tuple(b["idx"][:, 1:].T)
    off = truth["offset"]
    clean = truth["reference_observed"] & ~truth["missing"] & ~off
    verify(m, token, valid=int(valid.sum()), offsets=int(off.sum()), untouched=int(clean.sum()))
    for name, d in values.items():
        present = limb | added if name == "full" else limb
        decision = accepted(valid, present, d["ext"])
        mask = d["accepted"]
        after = d["after_offsets"]
        need(
            d["scheme"].item() == name
            and np.array_equal(d["has_evidence"], present)
            and np.array_equal(d["decision"], decision)
            and not mask[~alarm].any()
            and np.array_equal(mask[loc], decision)
            and np.array_equal(after[mask], d["candidate_xy"][decision])
            and np.array_equal(after[~mask], z["raw"][~mask], equal_nan=True),
            token + " 写回掩码或实值不符",
        )
        modified = np.linalg.norm(after - z["raw"], axis=-1) > EPS
        need(np.array_equal(modified, d["changed"]), token + " 实改掩码错位")
        error = fsum(
            np.linalg.norm(after[off] - truth["reference"][off], axis=-1)
            / scales[np.nonzero(off)[1]]
        )
        verify(
            m["methods"][name],
            token,
            evidence=int(present.sum()),
            accepted=int(decision.sum()),
            modified=int((clean & modified).sum()),
            modified_index=np.flatnonzero((clean & modified)[loc]).tolist(),
            error_sum=error,
            decision_id=fp(
                [
                    token,
                    m["pad_sha256"],
                    arrays_id({k: v for k, v in d.items() if k not in ("token", "method")}),
                ]
            ),
        )
    rejected = added & ~b["decision"]
    avoided = rejected & clean[loc] & a["changed"][loc]
    need(np.array_equal(a["decision"] ^ b["decision"], rejected), token + " 转拒位置不符")
    affected = []
    for i in np.flatnonzero(rejected):
        t, p, j = b["idx"][i, 1:]
        point = dict(
            alarm_index=int(i),
            key=key_at(m, z, t, p, j),
            offset=bool(off[t, p, j]),
            changed=bool(a["changed"][t, p, j] or b["changed"][t, p, j]),
        )
        if off[t, p, j]:
            point.update(gain(b, truth, scales, i))
        affected.append(point)
    verify(
        m,
        token,
        added=np.flatnonzero(added).tolist(),
        rejected=np.flatnonzero(rejected).tolist(),
        avoided=np.flatnonzero(avoided).tolist(),
        no_evidence=np.flatnonzero(no).tolist(),
        affected=affected,
        full_id=m["methods"]["full"]["decision_id"],
    )
