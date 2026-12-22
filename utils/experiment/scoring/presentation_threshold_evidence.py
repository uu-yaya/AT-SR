"""只读解封 P2 的合成回执。旧路径仅取末级运行名，所有实际根由调用方指定。"""

from pathlib import Path
import os

import numpy as np

from utils.io import need
from ..inputs.build import fingerprint as fp
from ..inputs.manifests import content
from ..pad_contract import arrays, arrays_id, key
from .presentation_archive import document

SCOPE = "synthetic-Verify"
SCHEMA = "atsr.pad.verify.v1"
JOINT = "atsr.presentation.d3.v1"
ALPHA = [0.001, 0.002, 0.005, 0.01, 0.02]
SWEEP = [f"sweep-{i}" for i in range(1, 6)]
METHODS = ["Full", "MedSub", "ScaleNorm", "PeakFilter"]
PAIR = ["G", "J"]
CONDS = ["C0", "C3", "C4", "C5", "C6"]
METRICS = ["cov", "rec", "prec", "uar"]
VERIFY = dict(mode="Verify", scope=SCOPE)
# 已核的两版 PAD 检测器仅用于不同划分。评分代码和片段选择规则相同。
DETECTOR = {
    "test": "30894f84201f95f37cd01427144eed00ee25f210a969a622a7253c0719572154",
    "validation": "b14e80c55a90b8c613d0f15c6a6a117702f74f78c37e28563cad73c66d88bc53",
}
SCORER = "d2e2fc8b606fabf8ab0c857cac118ae93d5da24ec10418d9a8545e5762dcfe04"
VERSION = "51e7a4e241de86c9e71c353c66abb7bd10bf21923a412136063cdb29db6fea90"


def verify(item, where, **required):
    for k, v in required.items():
        need(k in item and fp(item[k]) == fp(v), f"{where}/{k} 缺失或不符")


def joined(path, digest):
    doc = document(path, digest)
    if doc["schema"] == SCHEMA and doc.get("purpose") in ("1.3A", "1.3B"):
        raise FileNotFoundError("图 D3 同时需要验证五档与测试迁移回执，请提供联合清单")
    verify(doc, "图 D3", schema=JOINT, entry="atsr-score", formal=False, **VERIFY)
    need(
        set(doc) == {"schema", "entry", "formal", "scope", "mode", "sources"}
        and set(doc["sources"]) == {"validation", "test"},
        "联合清单字段不符",
    )
    out = []
    for split in ("validation", "test"):
        item = doc["sources"][split]
        rel = Path(item["path"])
        need(
            set(item) == {"path", "sha256"}
            and not rel.is_absolute()
            and ".." not in rel.parts
            and rel.as_posix() == item["path"],
            f"{split} 路径不符",
        )
        out.append((Path(path).parent / rel, key(item["sha256"])))
    return out


def roster(members, split, conditions):
    base = [
        (x["video"], x["anchor"], key(x["source_id"])) for x in members if x["condition"] == "C0"
    ]
    draws = [(c, d) for c in conditions for d in ([None] if c == "C0" else [1, 2, 3])]
    need(
        base
        and base == sorted(base)
        and len(set(a[:2] for a in base)) == len({a[2] for a in base}) == len(base),
        "名册为空、重复或乱序",
    )
    need(len(members) == len(base) * len(draws), "条件轮次成员不全")
    seeds = {}
    for (v, a, src, c, d), m in zip(
        ((v, a, s, c, d) for v, a, s in base for c, d in draws), members, strict=True
    ):
        token = fp([[split, v, a, c, d], key(m["input_id"]), key(m["observable_id"])])
        verify(
            m,
            token,
            split=split,
            video=v,
            anchor=a,
            source_id=src,
            condition=c,
            draw=d,
            sample=f"{v}-{a}",
            token=token,
        )
        key(m["truth_id"])
        seed = m["seed"]
        need(
            seed is None
            if d is None
            else type(seed) is int and seed >= 0 and seeds.setdefault(d, seed) == seed,
            f"{token} 轮次不符",
        )
    need(len(set(seeds.values())) == 3, "三轮种子重复")


def receipt(path, digest, purpose):
    doc = document(path, digest)
    split = "validation" if purpose == "1.3A" else "test"
    rules = {"1.2": METHODS, "1.3A": SWEEP, "1.3B": PAIR}[purpose]
    cond = CONDS[:3] if split == "validation" else CONDS
    n = len(doc["members"])
    verify(
        doc,
        "P2",
        schema=SCHEMA,
        entry="atsr-score",
        ok=True,
        purpose=purpose,
        conditions=cond,
        actual=n,
        expected=n,
        selection_version=VERSION,
        **VERIFY,
    )
    need(
        doc.get("formal", False) is False
        and doc.get("formal_eligible", False) is False
        and fp(doc["detector"]) == DETECTOR[split]
        and fp(doc["implementation"]) == SCORER,
        "P2 版本或用途错误",
    )
    roster(doc["members"], split, cond)
    need(set(doc["decisions"]) == set(rules), "方案缺漏或多余")
    first = doc["decisions"][rules[0]]["policy"]
    for i, name in enumerate(rules):
        side = doc["decisions"][name]
        policy = side["policy"]
        verify(
            policy,
            name,
            scope=SCOPE,
            rule=name,
            training=key(first["training"]),
            full_threshold=doc["detector"]["parameters"]["threshold"],
            peak=name != "PeakFilter",
            joints=first["joints"],
        )
        key(side["sha256"])
        key(policy["calibration"])
        key(policy["parameter"])
        if name not in METHODS[1:]:
            verify(
                policy,
                name,
                preset=0.005,
                alpha=ALPHA[i] if split == "validation" else 0.005,
                calibration=first["calibration"],
                status="fixture_only",
            )
    return doc


def basename(path):
    name = Path(path).name
    need(name not in ("", ".", ".."), "缺少运行标识")
    return name


def calibrations(seal, doc, rules):
    root = Path(os.path.abspath(seal))
    main = doc["decisions"][rules[0]]["policy"]
    need(
        root.name == "calibration.json" and root.parent.name == basename(main["calibration_run"]),
        "标定运行名不符",
    )
    cal = document(root, main["calibration"])
    verify(
        cal,
        "标定",
        entry="atsr-predict",
        ok=True,
        schema="atsr.pad.calibration.v1",
        public_sha256=main["training"],
        **VERIFY,
    )
    evidence = {}
    for name in rules:
        p = doc["decisions"][name]["policy"]
        if name in METHODS[1:]:
            folder = root.parents[2] / "components" / basename(p["calibration_run"]) / name
            sign = document(folder / "receipt.json", p["calibration"])
            verify(
                sign,
                name,
                entry="atsr-predict",
                schema=SCHEMA,
                ok=True,
                component=name,
                role="ablation",
                public_sha256=p["training"],
                parameter=p["parameter"],
                **VERIFY,
            )
            value = document(folder / "parameter.json", p["parameter"])
            verify(
                value,
                name,
                component=name,
                unit=p["unit"],
                role="ablation",
                value=p["threshold"],
                **VERIFY,
            )
            fitted = value["value"]
        else:
            strategy = "J" if name == "J" else "G"
            verify(cal["parameters"], name, **{strategy: p["parameter"]})
            verify(cal["contract"]["profile"], name, joints=p["joints"], unit=p["unit"])
            value = document(root.with_name(strategy + ".json"), p["parameter"])
            alpha = [0.005] * 17 if name == "J" else ALPHA
            verify(value, name, strategy=strategy, alpha=alpha, unit=p["unit"], **VERIFY)
            cells = cal["joints" if name == "J" else "global"]
            need(
                [c["threshold"] for c in cells] == value["thresholds"]
                and [c["alpha"] for c in cells] == alpha,
                "标定阈值或顺序不符",
            )
            fitted = value["thresholds"] if name == "J" else value["thresholds"][2]
            # 上游合成 Full/G 总是用冻结值，绝不以合成标定结果替换。
            verify(p, name, threshold=fitted if name == "J" else p["full_threshold"])
        evidence[name] = dict(
            calibration=p["calibration"],
            parameter=p["parameter"],
            training=p["training"],
            fitted=fitted,
            applied=p["threshold"],
            unit=p["unit"],
            decision=doc["decisions"][name]["sha256"],
        )
    return cal, evidence


def masks(root, run, doc, frozen, rules):
    n = len(doc["members"])
    result = {}
    origin = dict(
        index=frozen["sha256"],
        preparation=doc["preparation_sha256"],
        run=run.name,
        sha256=doc["seal_sha256"],
        ticket=doc["public_sha256"],
    )
    for name in rules:
        side = doc["decisions"][name]
        loc = root / "decisions" / basename(side["path"])
        record = document(loc / "decision.json", side["sha256"])
        verify(
            record,
            name,
            entry="atsr-predict",
            schema=SCHEMA,
            ok=True,
            mode="Verify",
            rule=name,
            name=loc.name,
            actual=n,
            expected=n,
            origin=origin,
            policy=side["policy"],
        )
        data = arrays(loc / "alarm.npz", record["sha256"])
        alarm = data["alarm"]
        need(
            set(data) == {"alarm"}
            and alarm.dtype == bool
            and alarm.shape == (n, 16, 12, 17)
            and int(alarm.sum()) == record["alarms"],
            f"{name} 报警封存不符",
        )
        if name in METHODS[1:]:
            need(len(record["derived"]) == n, f"{name} 逐件掩码证据不全")
        result[name] = (alarm, record.get("derived"))
    return result


def trace(z, pred):
    token = key(pred["token"])
    need(
        z["token"].item() == token
        and z["restricted_id"].item() == pred["restricted_id"]
        and z["joints"].tolist() == list(range(17))
        and z["frames"].tolist() == list(range(2, 18)),
        f"{token} 片段或坐标轴不符",
    )
    pre, can, peak, score = z["pre_score"], z["can"], z["peak"], z["score"]
    domain = z["detection_domain"][2:18]
    valid = np.isfinite(pre)
    expected = domain & valid[1:-1] & valid[:-2] & valid[2:]
    need(
        can.dtype == peak.dtype == bool
        and np.array_equal(can, expected)
        and np.array_equal(pre[1:-1][can], score[can]),
        f"{token} 公共可判定掩码或分数错位",
    )
    need(
        np.array_equal(peak, can & (score > pre[:-2]) & (score >= pre[2:])), f"{token} 峰值位置不符"
    )
    return domain, can, peak, score


def check_masks(z, pred, doc, sides, i):
    domain, can, peak, score = trace(z, pred)
    common = content(can)
    check = {}
    alarms = {}
    for name, (values, derived) in sides.items():
        alarm = values[i]
        label = f"{name}/{pred['token']}"
        need(not (alarm & ~can).any(), label + " 报警超出公共掩码")
        if name in METHODS[1:]:
            verify(derived[i], label, can=common)
            if name == "PeakFilter":
                verify(derived[i], label, selected=common, scores=content(z["pre_score"]))
                need(
                    np.array_equal(
                        alarm, can & (score > doc["decisions"][name]["policy"]["threshold"])
                    ),
                    label + " 去峰值筛选报警不符",
                )
            check[name] = derived[i]
        else:
            target = peak & (score > doc["decisions"][name]["policy"]["threshold"])
            need(
                np.array_equal(alarm, target)
                and (name == "J" or np.array_equal(alarm, z["alarm"])),
                label + " 全局或逐关节报警错位",
            )
            check[name] = dict(can=common, scores=content(score), selected=content(peak))
        alarms[name] = alarm
    return domain, can, alarms, check


def rate(n, d):
    need(type(n) is type(d) is int and 0 <= n <= d, "非法分子分母")
    return dict(numerator=n, denominator=d, value=n / d if d else None)


def counts(domain, can, alarm, off, background):
    hits = int((alarm & off).sum())
    return dict(
        cov=rate(int(can.sum()), int(domain.sum())),
        rec=rate(hits, int(off.sum())),
        prec=rate(hits, int(alarm.sum())),
        uar=rate(int((alarm & background).sum()), int(background.sum())),
    )


def training(folder, cal, doc):
    transfer = doc["report"].get("transfer")
    if not doc.get("transfer") or not transfer:
        raise FileNotFoundError("图 D3 右栏缺测试或训练迁移分支")
    main = doc["decisions"]["G"]["policy"]
    verify(doc["training"], "训练标定", scope=SCOPE, seal=main["calibration"])
    verify(transfer, "迁移", scope=SCOPE, split="test", strategy="G", threshold=main["threshold"])
    need(main["threshold"] == cal["global"][2]["threshold"], "跨划分全局阈值不一致")
    rows = transfer["training_members"]
    preds = document(folder / "predictions.json", cal["predictions"])
    need(
        len(preds)
        == cal["expected"]
        == cal["actual"]
        == len(rows)
        == len({m["token"] for m in rows})
        > 0,
        "训练 C0 成员重复或缺失",
    )
    for m, p in zip(rows, preds, strict=True):
        z = arrays(folder / (key(p["token"]) + ".npz"), p["sha256"])
        domain, can, peak, score = trace(z, p)
        metrics = {}
        for name in PAIR:
            alarm = peak & (score > doc["decisions"][name]["policy"]["threshold"])
            metrics[name] = counts(domain, can, alarm, np.zeros_like(can), z["observed"][2:18])
        verify(
            m,
            p["token"],
            metrics=metrics,
            token=p["token"],
            sample=f"{m['video']}-{int(z['anchor'])}",
        )
    return rows


def open_test(path, doc, seal, binding, rules, *, transfer=False):
    if seal is None or binding is None:
        raise FileNotFoundError(
            "需要 --seal 标定 calibration.json 及 --binding 对应 P0 合成批次文件"
        )
    root = Path(os.path.abspath(path)).parents[1]
    run = root / "runs" / basename(doc["run"])
    frozen = document(run / "predictions_frozen.json", doc["seal_sha256"])
    n = len(doc["members"])
    verify(
        frozen,
        "公共轨迹",
        entry="atsr-predict",
        schema=SCHEMA,
        run=run.name,
        mode="Verify",
        ok=True,
        expected=n,
        actual=n,
        detector=doc["detector"],
        public_sha256=doc["public_sha256"],
        preparation_sha256=doc["preparation_sha256"],
    )
    preds = document(run / "predictions.json", frozen["sha256"])
    private = document(root / "private.json", doc["private_sha256"])
    verify(private, "合成成员", batch=doc["batch"], expected=n, actual=n, ok=True, **VERIFY)
    cal, policies = calibrations(seal, doc, rules)
    sides = masks(root, run, doc, frozen, rules)
    batch = document(binding, doc["batch"]["sha256"])
    verify(batch, "P0 批次", scope=SCOPE, formal=False, split="test")
    need(fp(batch) == doc["batch"]["id"], "P0 批次 ID 不符")
    truth_root = Path(os.path.abspath(binding)).parents[2]
    items = {m["input_id"]: m for m in batch["inputs"]}
    need(len(items) == len(batch["inputs"]), "P0 重复输入")
    evidence = []
    for i, (m, p, ref) in enumerate(zip(doc["members"], preds, private["members"], strict=True)):
        token = m["token"]
        verify(ref, token, **{k: m[k] for k in ref if k != "restricted_id"})
        verify(p, token, token=token, restricted_id=ref["restricted_id"])
        row = items[m["input_id"]]
        verify(
            row,
            token,
            synthetic=True,
            **{
                k: m[k]
                for k in (
                    "split",
                    "video",
                    "anchor",
                    "condition",
                    "draw",
                    "seed",
                    "source_id",
                    "observable_id",
                    "truth_id",
                )
            },
        )
        if rules == PAIR:
            verify(m, token, off_id=row.get("off_id"), direction_id=row.get("direction_id"))
        rel = Path(row["evaluation_only"])
        need(
            not rel.is_absolute()
            and ".." not in rel.parts
            and rel.parent.name == "evaluation_only"
            and rel.parts[0] == "Verify",
            token + " 非法评分目录",
        )
        truth = arrays(truth_root / rel, row["files"]["truth"])
        need(arrays_id(truth) == m["truth_id"], token + " 评分身份错误")
        z = arrays(run / (token + ".npz"), p["sha256"])
        domain, can, alarms, check = check_masks(z, p, doc, sides, i)
        refobs, missing, offset = (truth[k] for k in ("reference_observed", "missing", "offset"))
        need(
            np.array_equal(z["observed"], refobs & ~missing & ~z["nonfinite"])
            and not (offset & missing).any()
            and not offset[[0, 1, 18, 19]].any(),
            token + " 观测或偏移不符",
        )
        metrics = {
            name: counts(domain, can, a, offset[2:18], (refobs & ~missing & ~offset)[2:18])
            for name, a in alarms.items()
        }
        verify(m, token, metrics=metrics)
        evidence.append(
            dict(token=token, prediction=p["sha256"], truth=row["files"]["truth"], checks=check)
        )
    train = training(Path(os.path.abspath(seal)).parent, cal, doc) if transfer else []
    return dict(policies=policies, checks=evidence, training=train)
