"""P1 配对签收及两侧封存的只读核验。只从显式指定的目录读取，忽略历史命令路径。"""

from pathlib import Path
import numpy as np

from utils.io import need
from ..inputs.build import fingerprint as fp
from ..pad_contract import arrays, key
from .presentation_archive import document

TRANSITIONS = "detection-transitions"
EXAMPLES = "detection-examples"
SCHEMA = "atsr.pad.verify.v1"
IMPL = "40b118a7061685369f5f5ce45a08365b295489af98f4512f78b23c680f1b3fd7"
RULE = "c72dc4856d351bfa819f0affcbb0183584cfb05412873d81a6c74a2b0aa3bf40"
DETECTOR = {
    "A": "79657b4bbc04846848b6c3bda38165a1c956595fd172dd0a8cb19d75a348213c",
    "B": "fa877b46b53edcebe0c814be089f4f002f5d329213053378e9282676b72350cd",
}
CONDITIONS = ("C0", "C1", "C2", "C4", "C5", "C6")
DRAWS = [(c, d) for c in CONDITIONS for d in ([None] if c == "C0" else [1, 2, 3])]
STATES = ["undecidable", "missed", "hit"]


def verify(row, where, **expected):
    for k, v in expected.items():
        need(k in row and fp(row[k]) == fp(v), f"{where}/{k} 缺失或不符")


def receipt(path, digest, query):
    r = document(path, digest)
    members = r["members"]
    n = len(members)
    verify(
        r,
        "P1",
        schema=SCHEMA,
        entry="atsr-score",
        scope="synthetic-Verify",
        mode="Verify",
        ok=True,
        report_state="verified",
        actual=n,
        expected=n,
        eligibility=dict(neither=0, A_only=1, B_only=2, both=3, outside=255),
    )
    need(
        r.get("formal", False) is False
        and r.get("formal_eligible", False) is False
        and fp(r["implementation"]) == IMPL
        and set(r["runs"]) == {"A", "B"},
        "P1 评分方案或版本不符",
    )
    key(r["batch"]["id"])
    key(r["batch"]["sha256"])
    for side, run in r["runs"].items():
        verify(
            run,
            side,
            batch=r["batch"],
            expected=n,
            scope=r["scope"],
            public_sha256=r["runs"]["A"]["public_sha256"],
        )
        need(fp(run["detector"]) == DETECTOR[side], side + " 检测器版本不符")
        for name in ("public_sha256", "private_sha256", "seal_sha256"):
            key(run[name])
    requested = ("metrics", "transitions") if query == TRANSITIONS else ("cases",)
    reports = {}
    for name in requested:
        if name not in r["reports"]:
            raise FileNotFoundError(f"P1 缺少 {name} 报告")
        file = r["reports"][name]
        need(file["file"] == name + ".json" and name in r["requested_reports"], "P1 报告登记错误")
        reports[name] = document(Path(path).with_name(file["file"]), file["sha256"])
    if query == EXAMPLES:
        need(r["rule_id"] == RULE and fp(reports["cases"]["rule"]) == RULE, "P1 案例规则错误")
        verify(
            reports["cases"],
            "D1(e)",
            scope=r["scope"],
            batch_id=r["batch"]["id"],
            conditions=list(CONDITIONS),
            rule_id=RULE,
            candidate_fields=["class", "source_index", "group", "reason", "B_score"],
        )
    roster = [(m["video"], m["anchor"], m["source_id"]) for m in members if m["condition"] == "C0"]
    need(
        roster
        and sorted(roster) == roster
        and len({p[:2] for p in roster}) == len(roster)
        and len({m["token"] for m in members}) == n == len(roster) * len(DRAWS),
        "P1 名册缺失或重复",
    )
    seeds = {}
    for m, (v, a, s, c, d) in zip(
        members, [(v, a, s, c, d) for v, a, s in roster for c, d in DRAWS], strict=True
    ):
        token = fp([["test", v, a, c, d], key(m["input_id"]), key(m["observable_id"])])
        verify(
            m,
            token,
            split="test",
            video=v,
            anchor=a,
            sample=f"{v}-{a}",
            source_id=key(s),
            condition=c,
            draw=d,
            token=token,
            details=token + ".npz",
        )
        key(m["truth_id"])
        key(m["sha256"])
        need(
            set(m["predictions"]) == {"A", "B"} and all(key(x) for x in m["predictions"].values()),
            token + " 封存身份错误",
        )
        seed = m["seed"]
        need(
            seed is None
            if d is None
            else type(seed) is int and seed >= 0 and seeds.setdefault(d, seed) == seed,
            token + " 种子不符",
        )
    need(len(set(seeds.values())) == 3, "P1 重复种子")
    return r, reports


def checked_points(folder, m):
    """直接复核逐点配对、分子和转移方向。偏移总数按签收的人工偏移分母核对。"""
    token = m["token"]
    z = arrays(folder / m["details"], m["sha256"])
    mask = z["eligibility"]
    need(
        z["token"].item() == token
        and mask.shape == (16, 12, 17)
        and np.array_equal(z["frames"], np.arange(2, 18))
        and np.array_equal(z["joints"], np.arange(17))
        and len(set(z["persons"])) == 12
        and np.array_equal(z["source_frames"], z["frames"] + m["anchor"] - 10)
        and np.isin(mask, [0, 1, 2, 3, 255]).all(),
        token + " 配对位置错误",
    )
    domain = mask != 255
    counts = [int((mask == i).sum()) for i in range(4)]
    verify(m, token, counts=counts)
    positions = m["analysis"].get("transitions")
    mixed = m["condition"] in ("C5", "C6")
    need(isinstance(positions, list) == mixed, token + " 转移明细缺失或条件错误")
    slots = {int(v): p for p, v in enumerate(z["persons"])}
    offset = np.zeros_like(domain)
    previous = None
    for t, f, person, j, x, y, end in positions or []:
        loc = t - 2, slots[person], j
        need(
            2 <= t <= 17
            and 0 <= j < 17
            and domain[loc]
            and int(z["source_frames"][t - 2]) == f
            and (previous is None or loc > previous)
            and type(end) is bool
            and (not end or x == 0),
            token + " 重复、错位或无效端点",
        )
        previous = loc
        offset[loc] = True
    for side, bit in (("A", 1), ("B", 2)):
        can = domain & ((mask & bit) != 0)
        alarm = z["alarm_" + side.lower()]
        hit = z["hit_" + side.lower()]
        need(
            alarm.dtype == hit.dtype == bool
            and hit.shape == alarm.shape == domain.shape
            and not (alarm & ~can).any()
            and not (hit & ~alarm).any(),
            token + " 报警资格不符",
        )
        if mixed:
            need(np.array_equal(hit, alarm & offset), token + " 检出点错位")
            for t, _, p, j, x, y, _ in positions:
                loc = t - 2, slots[p], j
                need(
                    (x if side == "A" else y) == int(can[loc]) + int(alarm[loc]),
                    token + " 转移方向错误",
                )
        rates = m["rates"][side]
        denom = rates["rec"]["denominator"]
        need(
            type(denom) is int
            and int(hit.sum()) <= denom <= int(domain.sum())
            and (not mixed or denom == len(positions))
            and (m["condition"] in ("C4", "C5", "C6") or denom == 0),
            token + " 偏移分母错误",
        )
        for name, num, den in [
            ("cov", int(can.sum()), int(domain.sum())),
            ("rec", int(hit.sum()), denom),
        ]:
            verify(
                rates[name],
                token + "/" + side + "/" + name,
                numerator=num,
                denominator=den,
                value=num / den if den else None,
            )
    need(
        m["rates"]["A"]["rec"]["denominator"] == m["rates"]["B"]["rec"]["denominator"],
        token + " 召回率分母不同",
    )
    return z


def frozen(path, r, side):
    if path is None:
        raise FileNotFoundError(
            "D1(e) 需 --seal 指定 A 且 --binding 指定 B 的 predictions_frozen.json"
        )
    path = Path(path)
    run = r["runs"][side]
    seal = document(path, run["seal_sha256"])
    verify(
        seal,
        side,
        schema=SCHEMA,
        mode="Verify",
        entry="atsr-predict",
        ok=True,
        detector=run["detector"],
        actual=r["actual"],
        expected=r["actual"],
        public_sha256=run["public_sha256"],
        run=Path(run["run"]).name,
    )
    rows = document(path.with_name("predictions.json"), seal["sha256"])
    index = {}
    for row, m in zip(rows, r["members"], strict=True):
        token = m["token"]
        verify(
            row,
            token,
            token=token,
            sha256=m["predictions"][side],
            reject=m["reject_" + side.lower()],
        )
        index[token] = row
    return path.parent, index, {v: k for k, v in seal["score_reasons"].items()}


def load(bundle, m, side):
    folder, index, _ = bundle
    token = m["token"]
    z = arrays(folder / (token + ".npz"), index[token]["sha256"])
    need(
        z["token"].item() == token
        and z["scheme"].item() == side
        and z["restricted_id"].item() == index[token]["restricted_id"]
        and int(z["anchor"]) == m["anchor"]
        and np.array_equal(z["source_frames"], np.arange(20) + m["anchor"] - 10)
        and np.array_equal(z["frames"], np.arange(2, 18))
        and np.array_equal(z["score_frames"], np.arange(1, 19))
        and np.array_equal(z["joints"], np.arange(17))
        and int(z["reject"]) == index[token]["reject"],
        token + " 封存位置、方案或输入错误",
    )
    return z
