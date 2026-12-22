"""P7 V16。以合成 C0 还原评价位置，从封存的骨段长度复查门控和实际写回。"""

from math import fsum
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from utils.io import need
from utils.readers.anatomy import COCO, torso_scales
from ..inputs.build import fingerprint as fp
from ..pad_contract import arrays, arrays_id, key
from .presentation_archive import document

TEST = "no-evidence"
FIG = "gate-sweep"
TABLE = "gate-thresholds"
FREEZE = 0.18359375
MULTIPLIERS = [0.0, 0.5, 1.0, 1.5, 2.0]
METHODS = ["retain", "full"]
SPLITS = {"gate": "test", "sweep": "validation"}
CONDITIONS = {"gate": ["C0", "C4", "C5", "C6"], "sweep": ["C0", "C3", "C4", "C5"]}
SCHEMA = "atsr.sor.stage.v1"
# 签收版本来自 #65 及 #66。核验记录中的摘要，不加载评分及预测模块。
VERSIONS = {
    "retain": "e5d5120c6777317d42cba90153baff4b6023913e0d53ecdb092e3c0779a06cbf",
    "full": "a08af45e25fc1fbfdf4073d528a8b3c132088abb6e60ab9fb3a45bdc40ab7c0e",
    "O-FB": "8f93f72a1b84e00514cc85264dbb97c6193979c0d840f6587efb4dea5e3fbda7",
}
IMPL = {
    "gate": "dd511377c6b7a7baeec61593a8d64d336150dd6fc75537bed5c29357ad95f325",
    "sweep": "1cf804ba467f5af10c675870607cb9a52f94d0807fbfd66cdeb2a1921b198a03",
}
MEASURE = {
    "gate": "55c4a15bba81db6c92676a8551ff48533f2953e0e2448ab18995b8be231e80ac",
    "sweep": "50439c92d04f82b8b4107d68750683e86aace2a743cf3db8082e13452f3de05d",
}
PAD = "30894f84201f95f37cd01427144eed00ee25f210a969a622a7253c0719572154"


def same(x, y, label):
    need(fp(x) == fp(y), label + " 不符")


def fields(obj, label, **expected):
    for k, v in expected.items():
        need(k in obj, f"{label} 缺 {k}")
        same(obj[k], v, f"{label}/{k}")


def rule(name):
    return dict(
        fallback="F3",
        method="G2",
        threshold=FREEZE,
        no_virtual="F2" if name == "retain" else "F1",
    )


def config(cfg, stage, peer=False):
    fields(
        cfg,
        stage,
        schema="atsr.sor.verify.v1",
        scope="synthetic-Verify",
        mode="Verify",
        split=SPLITS[stage],
    )
    need(
        cfg["purpose"]
        in (
            ("2.2B", "2.3A1") if peer else ("2.3A1",) if stage == "gate" else ("2.3A2",)
        ),
        stage + " 用途错误",
    )
    same(sorted(cfg["conditions"]), CONDITIONS[stage], stage + " 条件")


def receipt(path, digest, stage):
    r = document(path, digest)
    fields(
        r,
        stage,
        schema=SCHEMA,
        stage=stage,
        mode="Verify",
        entry="atsr-score",
        formal=False,
        ok=True,
        scope="synthetic-Verify",
        implementation=IMPL[stage],
        measure_sha256=MEASURE[stage],
        stats_sha256="c0b74b5eb6aa4c5bd4723626517a07bc2b3fc7f6a02f29a0111dd46c13319b17",
        binding_sha256="3e4f8a943bd5a0da4507e04466512fe401144fda238d2cd679cd3fee8284dbf8",
        references_sha256="495025d846bde66d4e6eb0e0d9239e53af22dab92c19854706a6a47ad375fc38",
        quality_sha256="e1f9593f4f80bc0ea2dc8b7dc1d9e83be2aae7820a59cddac9d397f4f6a72195",
        blce_check_sha256="59927d810a7be031b8dee863f17baadce1bfae0a83e16e9ea6d8cc9e806bdc85",
    )
    config(r["config"], stage)
    need(
        r.get("formal_eligible", False) is False
        and Path(r["details"]).name == "clips.json",
        "合成签收范围或明细位置错误",
    )
    methods = METHODS if stage == "gate" else ["O-FB"]
    same(sorted(r["seals"]), sorted(methods), "封存方案")
    if stage == "gate":
        fields(r, stage, policies={k: rule(k) for k in METHODS})
        peer = r["peer"]
        config(peer["config"], stage, True)
        fields(peer, "D9 对照", source=r["source"], public=r["public"])
        key(peer["config_sha256"])
    src = r["source"]
    fields(
        src,
        stage,
        matrix="d3e30b6ca93040f7aa83c37fc4df7b4698a7b5226e9d45fc447b2318996d9039",
        weights=None,
    )
    for pin in (
        r["public"],
        r["config_sha256"],
        src["pad_seal"],
        src["batch"]["id"],
        src["batch"]["sha256"],
    ):
        key(pin)
    versions = [
        (c, d) for c in CONDITIONS[stage] for d in ([None] if c == "C0" else [1, 2, 3])
    ]
    groups = src["groups"]
    same([(g["condition"], g["draw"]) for g in groups], versions, "条件和轮次")
    clips = document(path.with_name("clips.json"), r["details_sha256"])
    fields(r, stage, actual=len(clips))
    n, rem = divmod(len(clips), len(groups))
    need(
        type(clips) is list
        and n
        and not rem
        and len({key(g["group"]) for g in groups}) == len(groups)
        and len({key(c["token"]) for c in clips}) == len(clips),
        "缺成员或组号重复",
    )
    ids = [(m["video"], m["anchor"], key(m["source_id"])) for m in clips[:n]]
    need(
        ids == sorted(ids)
        and len({(v, a) for v, a, s in ids}) == len({s for v, a, s in ids}) == n,
        "同片段重复或错源",
    )
    for i, group in enumerate(sorted(groups, key=lambda g: g["group"])):
        d = group["draw"]
        for j, (v, a, s) in enumerate(ids):
            m = clips[n * i + j]
            fields(
                m,
                m["token"],
                **group,
                position=j,
                video=v,
                anchor=a,
                source_id=s,
                seed=([36, 4, 5][d - 1] if d else None),
            )
            key(m["input_id"])
            key(m["truth_id"])
    return r, clips, methods


def unseal(base, name, r, clips):
    ref = r["seals"][name]
    leaf = Path(ref["run"]).name
    need(leaf not in ("", ".", ".."), "封存文件夹错误")
    run = base / "runs" / leaf
    seal = document(run / "predictions_frozen.json", ref["sha256"])
    fields(
        seal,
        name,
        mode="Verify",
        schema=SCHEMA,
        ok=True,
        entry="atsr-predict",
        stage=r["stage"],
        method="O-FB",
        public=r["public"],
        run=leaf,
        actual=len(clips),
        expected=len(clips),
    )
    need(
        fp(seal["version"]) == VERSIONS[name] and fp(seal["detector"]) == PAD,
        name + " 版本错误",
    )
    prep = document(base / "prepared.json", seal["preparation_sha256"])
    fields(
        prep,
        name,
        public=r["public"],
        detector=seal["detector"],
        implementation="87d52127c88f84f918ffa9f67e48d1b6a90822afcbc6b603e5520640ce404f91",
    )
    key(prep["private_sha256"])
    index = document(run / "predictions.json", seal["sha256"])
    need(type(index) is list and len(index) == len(clips), name + " 成员索引不完整")
    groups = []
    for row, m in zip(index, clips, strict=True):
        fields(row, name, token=m["token"], group=m["group"], position=m["position"])
        key(row["result"])
        if not m["position"]:
            groups.append(dict(group=m["group"], members=[]))
        groups[-1]["members"].append(
            dict(position=m["position"], token=m["token"], sha256=key(row["sha256"]))
        )
    for g in groups:
        g["expected"] = len(g["members"])
        same(fp(g["members"]), g["group"], name + " 组摘要")
    same(
        fp(dict(schema="atsr.sor.public.v1", mode="Verify", groups=groups)),
        r["public"],
        name + " 公开名单",
    )
    return dict(
        run=run,
        public=base / "public",
        index=index,
        pins=dict(
            seal=ref["sha256"],
            index=seal["sha256"],
            preparation=seal["preparation_sha256"],
            version=VERSIONS[name],
        ),
    )


def read_arrays(path, digest):
    try:
        return arrays(path, digest)
    except BadZipFile as err:
        raise ValueError(f"损坏的归档 {path.name}") from err


def window(bundle, m):
    name = m["token"] + ".npz"
    z = read_arrays(bundle["public"] / name, m["sha256"])
    need(
        z["token"].item() == m["token"]
        and z["scheme"].item() == "B"
        and z["observed"].dtype == bool
        and z["observed"].shape == (20, 12, 17)
        and z["raw"].shape == (20, 12, 17, 2)
        and z["alarm"].shape == (16, 12, 17)
        and z["alarm"].dtype == bool
        and np.array_equal(z["frames"], np.arange(2, 18))
        and np.array_equal(z["alarm"], z["peak"] & (z["score"] > 1.330834063894972)),
        name + " PAD 成员或报警索引不符",
    )
    return z


def evaluation(base, z, clip):
    """合成 C0 与受扰窗口逐点对齐，回查观测掩码和实际偏移。"""
    seen = z["observed"]
    ref = base["raw"]
    label = clip["token"]
    need(
        z["anchor"].item() == clip["anchor"]
        and np.array_equal(z["source_frames"], np.arange(20) + clip["anchor"] - 10)
        and np.array_equal(z["persons"], base["persons"])
        and np.array_equal(z["joints"], np.arange(17))
        and np.isfinite(z["raw"][seen]).all()
        and not (seen & ~base["observed"]).any(),
        label + " C0 位置不符",
    )
    offset = seen & (z["raw"] != ref).any(axis=-1)
    clean = seen & ~offset
    scale, _ = torso_scales(ref, base["observed"], COCO)
    t, s, j = np.nonzero(offset)
    fields(clip, label, offsets=len(t), untouched=int(clean.sum()))
    if clip["condition"] == "C0":
        need(not len(t), "C0 不能带人工偏移")
    need(
        ((t >= 2) & (t <= 17)).all()
        and (scale[s] >= 5).all()
        and np.isfinite(scale[s]).all(),
        label + " 偏移帧或躯干尺度无效",
    )
    return ref, offset, clean, scale


def reductions(d):
    used = d["used"]
    count = used.sum(1)
    ref = d["reference"]
    need(
        used.dtype == bool
        and used.shape == (len(d["available"]), 3)
        and np.all(ref[used] > 0)
        and np.array_equal(d["segment_reason"] == "ok", used),
        "结构证据或排除原因错误",
    )

    def deviation(x):
        lengths = np.divide(x - ref, ref, out=np.zeros_like(ref), where=used)
        return np.divide(
            np.maximum(lengths, 0).sum(1),
            count,
            out=np.full(len(count), np.nan),
            where=count > 0,
        )

    score = deviation(d["before"]) - deviation(d["after"])
    need(
        np.isfinite(score[count > 0]).all()
        and np.array_equal(d["ext"], score, equal_nan=True),
        "骨长偏差减少量错误",
    )
    return score


def decisions(valid, used, score, method):
    limb = used[:, :2].any(1)
    head = used[:, 2]
    evidence = limb | head
    need(
        valid.dtype == bool
        and score.shape == valid.shape == evidence.shape
        and not (evidence & ~valid).any()
        and np.array_equal(evidence, np.isfinite(score)),
        "结构证据和减少量不匹配",
    )
    fallback = valid & ~evidence
    retain = method == "retain"
    branch = np.select(
        [limb, head, fallback],
        ["limb", "head_shoulders", "F2" if retain else "F1"],
        default="unavailable",
    )

    def select(k):
        return (evidence & (score > k * FREEZE)) | (fallback & (not retain))

    if method in METHODS:
        return select(1), branch
    need(method == "O-FB", "写回方案无效")
    return np.stack([select(k) for k in MULTIPLIERS] + [valid]), np.stack(
        [branch] * 5 + [np.where(valid, "all", "unavailable")]
    )


def inspect(z, d, method, member):
    token = member["token"]
    need(
        d.pop("token").item() == token and d.pop("method").item() == "O-FB",
        token + " 封存成员错误",
    )
    alarm = np.zeros_like(z["observed"])
    alarm[2:18] = z["alarm"]
    loc = np.nonzero(alarm)
    need(
        np.array_equal(d["idx"], np.column_stack((np.zeros(len(loc[0]), int), *loc)))
        and np.array_equal(d["observed_xy"], z["raw"][loc])
        and np.array_equal(d["observed"], z["observed"])
        and np.array_equal(d["occupied"], z["occupied"]),
        token + " 报警点或观测发生变化",
    )
    valid = d["available"]
    score = reductions(d)
    dec, branch = decisions(valid, d["used"], score, method)
    need(
        np.array_equal(dec, d["decision"])
        and np.array_equal(branch, d["branch"])
        and d["decision"].dtype == bool,
        token + " 接受判定或写回分支错误",
    )
    if method in METHODS:
        need(
            d["scheme"].item() == method
            and np.array_equal(d["has_evidence"], d["used"].any(1)),
            token + " 错误方案或证据",
        )
    for flag in ("accepted", "changed"):
        need(d[flag].dtype == bool, token + " 写回掩码类型错误")
    count = 1 if method in METHODS else 6
    shape = (() if count == 1 else (count,)) + alarm.shape
    accepted = np.zeros(shape, bool)
    accepted[..., alarm] = dec
    need(
        np.array_equal(accepted, d["accepted"])
        and d["after_offsets"].shape == (*shape, 2)
        and d["after_offsets"].dtype == np.float64,
        token + " 接受集合错误",
    )
    for i, row in enumerate(dec.reshape(count, len(valid))):
        expected = z["raw"].copy()
        chosen = tuple(ix[row] for ix in loc)
        expected[chosen] = d["candidate_xy"][row]
        x = d["after_offsets"] if count == 1 else d["after_offsets"][i]
        with np.errstate(invalid="ignore"):
            diff = np.linalg.norm(x - z["raw"], axis=-1)
        need(
            np.array_equal(x, expected, equal_nan=True)
            and np.isfinite(diff[chosen]).all()
            and np.array_equal(
                diff > 1e-6, d["changed"] if count == 1 else d["changed"][i]
            ),
            f"{token}/{method}/{i} 偏移校正坐标或实际修改错误",
        )
    return loc


def gate_clip(m, z, ref, offset, clean, scale, outputs, loc):
    a, b = [outputs[k] for k in METHODS]
    names = set(a) - {
        "scheme",
        "has_evidence",
        "decision",
        "branch",
        "accepted",
        "changed",
        "after_offsets",
    }
    same(
        arrays_id({k: a[k] for k in names}),
        arrays_id({k: b[k] for k in names}),
        "D9 两侧候选和证据",
    )
    rows = {}
    for name, d in outputs.items():
        diff = np.linalg.norm(d["after_offsets"][offset] - ref[offset], axis=-1)
        modified = d["changed"] & clean
        rows[name] = dict(
            evidence=int(d["has_evidence"].sum()),
            accepted=int(d["decision"].sum()),
            modified=int(modified.sum()),
            modified_index=np.flatnonzero(modified[loc]).tolist(),
            error_sum=fsum(diff / scale[np.nonzero(offset)[1]]),
            decision_id=fp([m["token"], m["pad_sha256"], arrays_id(d)]),
        )
    no = b["available"] & ~b["has_evidence"]
    need(np.array_equal(b["decision"] ^ a["decision"], no), "D9 决定差异超出无证据候选")
    affected = []
    for i in np.flatnonzero(no).tolist():
        t, s, j = (int(ix[i]) for ix in loc)
        r = dict(
            alarm_index=i,
            key=[m["video"], m["anchor"], int(z["persons"][s]), j, t],
            offset=bool(offset[t, s, j]),
            changed=bool(b["changed"][t, s, j]),
        )
        if r["offset"]:
            x, y = [
                float(np.linalg.norm((v - ref[t, s, j])[None, :], axis=1)[0] / scale[s])
                for v in (z["raw"][t, s, j], b["candidate_xy"][i])
            ]
            gain = x - y
            r.update(
                scale=float(scale[s]),
                input_error=x,
                candidate_error=y,
                gain=gain,
                category="beneficial"
                if gain > 1e-6
                else "harmful"
                if gain < -1e-6
                else "neutral",
            )
        affected.append(r)
    expected = dict(
        methods=rows,
        full_id=rows["full"]["decision_id"],
        affected=affected,
        no_evidence=np.flatnonzero(no).tolist(),
        direct_modified=np.flatnonzero(no & clean[loc] & b["changed"][loc]).tolist(),
    )
    fields(m, m["token"], **expected)
    return expected


def sweep_clip(m, z, ref, offset, clean, scale, d, base):
    errors = read_arrays(
        base / "errors" / (m["token"] + ".npz"), key(m["error_sha256"])
    )
    t, s, j = np.nonzero(offset)
    err = (
        np.linalg.norm(d["after_offsets"][:, offset] - ref[offset], axis=-1) / scale[s]
    )
    for name, x in dict(
        idx=np.column_stack((t, s, j)),
        slots=z["persons"][s],
        scale=scale[s],
        errors=err,
    ).items():
        need(np.array_equal(errors[name], x), f"{m['token']}/errors/{name} 不符")
    expected = dict(
        modified=d["changed"][:, clean].sum(1).tolist(),
        accepted=d["decision"].sum(1).tolist(),
        error_sum=[fsum(r) for r in err],
    )
    fields(m, m["token"], **expected)
    return expected


def evidence(path, digest, stage, seal=None, binding=None):
    r, clips, methods = receipt(path, digest, stage)
    need(stage == "gate" or binding is None, "验证阈值不接受测试配对封存")
    folders = {}
    for method in methods:
        location = seal if method == methods[0] else binding
        if location is None:
            base = path.parent / "material" / method
        else:
            f = Path(location).absolute()
            need(f.name == "prepared.json", "请明确指定对应的 prepared.json")
            base = f.parent
        folders[method] = unseal(base, method, r, clips)
    primary = folders[methods[0]]
    refs = {
        m["position"]: window(primary, primary["index"][i])
        for i, m in enumerate(clips)
        if m["condition"] == "C0"
    }
    data = []
    for i, m in enumerate(clips):
        item = primary["index"][i]
        z = window(primary, item)
        ref, off, clean, scale = evaluation(refs[m["position"]], z, m)
        outputs = {}
        for method, bundle in folders.items():
            row = bundle["index"][i]
            fields(row, m["token"], sha256=item["sha256"])
            d = read_arrays(bundle["run"] / (m["token"] + ".npz"), row["result"])
            loc = inspect(z, d, method, m)
            outputs[method] = d
        valid = int(d["available"].sum())
        fields(m, m["token"], valid=valid)
        if stage == "gate":
            fields(m, m["token"], pad_sha256=item["sha256"])
            stats = gate_clip(m, z, ref, off, clean, scale, outputs, loc)
        else:
            stats = sweep_clip(m, z, ref, off, clean, scale, d, path.parent)
        data.append(
            m
            | stats
            | dict(
                pad_sha256=item["sha256"],
                result_sha256={k: f["index"][i]["result"] for k, f in folders.items()},
                offsets_index=np.argwhere(off).tolist(),
                clean_bits=np.packbits(clean, bitorder="little").tobytes().hex(),
                candidate_index=d["idx"][:, 1:].tolist(),
                availability=d["available"].tolist(),
                evidence=d["used"].tolist(),
                reduction=[float(x) if np.isfinite(x) else None for x in d["ext"]],
                decisions={k: v["decision"].tolist() for k, v in outputs.items()},
            )
        )
    source = dict(
        receipt_sha256=digest,
        details_sha256=r["details_sha256"],
        stage=stage,
        split=SPLITS[stage],
        config_sha256=r["config_sha256"],
        batch=r["source"]["batch"]["sha256"],
        groups=r["source"]["groups"],
        public=r["public"],
        implementation=r["implementation"],
        measure=r["measure_sha256"],
        seals={k: f["pins"] for k, f in folders.items()},
    )
    return source, data, r["report"]
