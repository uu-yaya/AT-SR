"""P4 3.2 只读凭据。按签收位图复核依赖，显式提供同版封存后再复核逐点和逐值来源。"""

from base64 import b64decode, b64encode
import os
from pathlib import Path

import numpy as np

from utils.io import need
from ..inputs.build import fingerprint as fp
from ..pad_contract import arrays, arrays_id, key
from .presentation_archive import document

POINTS = "remaining-points"
COUNTS = "dependent-components"
BIAS = "residual-error"
SCHEMAS = {POINTS: "atsr.ofmr.D13a.v1", COUNTS: "atsr.ofmr.rmfm.v1", BIAS: "atsr.rmfm.D14.v1"}
CONDITIONS = ("C0", "C2", "C6", "C14")
LABELS = ("J_absolute", "J_relative", "V_1", "V_2", "B_vector", "B_angle", "M_1", "M_2")
SHAPE = (4, 4, 20, 216)
POINT_SHAPE = (20, 12, 17)
TOL = 1e-6
RECOVERY_VERSION = "059d2b610e78b7aed4da66ba5624c5a2a7e8030a626823a1e20fc8825f4fb3e6"
FEATURE_VERSION = "975e109a8e585de85b0d85545eb380867dc45a7f86805cd5f3a1cc8b809da547"
LAYOUT = "0b4819be0e0083a5642a681f79be0deb7f639f438dee79ced5ec6a781f2920df"


def verify(row, expected, where):
    for name, value in expected.items():
        need(name in row and fp(row[name]) == fp(value), f"{where}/{name} 缺失或不符")


def protocol(report, query):
    verify(
        report,
        dict(
            schema=SCHEMAS[query],
            entry="atsr-score",
            mode="Verify",
            scope="synthetic-Verify",
            formal=False,
            ok=True,
        ),
        "P4",
    )
    cmd = report["command"]
    need(
        report.get("formal_eligible", False) is False
        and cmd[:2] == ["atsr-score", "--score-recovery" if query == POINTS else "--score-rmfm"]
        and ("--d13a" in cmd) == (query == POINTS)
        and ("--d14" in cmd) == (query == BIAS),
        "P4 评分用途或命令不符",
    )
    rec = report if query == POINTS else report["recovery"]
    verify(
        rec,
        dict(
            experiment="3.2",
            formal=False,
            scope="synthetic-Verify",
            plan=report["plan"],
            batch=report["batch"],
            actual=len(report["members"]),
            expected=len(report["members"]),
        ),
        "M-B",
    )
    verify(report, dict(actual=len(report["members"]), expected=len(report["members"])), "P4")
    need(
        fp(rec["version"]) == RECOVERY_VERSION
        and rec["review"] == "78f5120477aa783477563190fe0948e1c2cccf70a0721adb602ab27ebeedfb8a"
        and fp(rec["checks"]) == "54a5385ff2ce075cf6ad0d5040df085169d5a5bf024e0a2c75b6ca84860b0ea1"
        and rec["mask_check"] == "e82a1636f0eddab3d7556d5f10ecb14cab32a6a5e3218ce9e507919dd53b7ded",
        "M-B 代码版本错误",
    )
    plan = rec["plan"]
    need(
        plan["mode"] == "Verify"
        and plan["formal"] is False
        and "3.2" in plan["experiments"]
        and plan["split"] == "test"
        and plan["matrix"] == "d3e30b6ca93040f7aa83c37fc4df7b4698a7b5226e9d45fc447b2318996d9039",
        "P4 协议不符",
    )
    need(
        set(rec["seals"]) == {"M-B"} and rec["seals"]["M-B"]["members"] == rec["sealed"],
        "M-B 数量或方案错误",
    )
    for pin in (
        report["prepared_sha256"],
        rec["prepared_sha256"],
        rec["batch"]["sha256"],
        rec["batch"]["id"],
        rec["seals"]["M-B"]["seal"],
    ):
        key(pin)
    if query == POINTS:
        need(
            report["verifier"]
            == "50c69b010d2fa0b7c57c9832783b64fb997f6d6232c056a45be1dc03fba40f9f",
            "D13(a) 版本错误",
        )
    else:
        need(
            fp(report["version"]) == FEATURE_VERSION
            and fp(report["layout"]) == LAYOUT
            and report["faults"] == []
            and report["verifier"]
            == "ae8759852f6ef679d5fd27e0803411f65eecc77fef300ac9be800a7701425d6d"
            and fp(report["rules"])
            == "e798443ea4999e807e80c25de0774482c929fa11f84d4d390be644a206026200"
            and key(report["seal"]),
            "RMFM 版本、结构或核查记录错误",
        )
        if query == BIAS:
            need(
                fp(report["extra"])
                == "9d56d40c383a5c6a74270b94d43828f2d7ba39b09545e34a8556bb3224e45610",
                "D14 版本错误",
            )
    return rec


def ordered(report, query):
    """每轮使用同一完整名册，保留实际合成分母，计划片段数不作本次分母。"""
    draws = [(c, d) for c in CONDITIONS for d in ([None] if c == "C0" else [1, 2, 3])]
    need(
        [(r["condition"], r["draw"]) for r in report["rounds"]] == draws
        and len(set(r["group"] for r in report["rounds"])) == len(draws),
        "重复、缺失或乱序轮次",
    )
    members = report["members"]
    roster = [(m["video"], m["anchor"], m["source_id"]) for m in members if m["condition"] == "C0"]
    need(
        roster
        and roster == sorted(roster)
        and len(set(x[:2] for x in roster)) == len(roster)
        and len({m["token"] for m in members}) == len(members) == len(roster) * len(draws),
        "片段缺失、重复或顺序不符",
    )
    expected = [(v, a, c, d) for v, a, _ in roster for c, d in sorted(draws)]
    need(
        expected == [(m["video"], m["anchor"], m["condition"], m["draw"]) for m in members],
        "成员或轮次顺序错误",
    )
    rounds, seeds = [], {}
    for r in report["rounds"]:
        c, d = r["condition"], r["draw"]
        group = key(r["group"])
        clips = [m for m in members if m["group"] == group]
        need(r["clips"] == len(roster) == len(clips), f"{c}/{d} 片段分母错误")
        for i, (m, (v, a, s)) in enumerate(zip(clips, roster, strict=True)):
            loc = f"{c}/{d}/{i}"
            token = fp([["test", v, a, c, d], key(m["input_id"]), key(m["observable_id"])])
            verify(
                m,
                dict(
                    token=token,
                    position=i,
                    condition=c,
                    draw=d,
                    source_id=s,
                    split="test",
                    video=v,
                    anchor=a,
                    sample=f"{v}-{a}",
                ),
                loc,
            )
            need(
                (m["seed"] is None) == (c == "C0")
                and (m["miss_id"] is None) == (c == "C0")
                and set(m["methods"]) == {"M-B"},
                loc + " 扰动或方法错误",
            )
            if d is not None:
                seed = m["seed"]
                need(
                    type(seed) is int and seed >= 0 and seeds.setdefault(d, seed) == seed,
                    loc + " 同一轮种子不符",
                )
                key(m["miss_id"])
            for field in ("source_id", "truth_id", "sha256", "window_id"):
                key(m[field])
            for field in ("result", "result_id"):
                key(m["methods"]["M-B"][field])
            if query != POINTS:
                verify(m["features"], dict(group=group, token=token, position=i), loc)
                for field in ("sha256", "state_id", "result", "result_id"):
                    key(m["features"][field])
        rounds.append((r, clips))
    need(len(set(seeds.values())) == 3, "三轮种子应各异")
    for (_, x), (_, y) in zip(rounds[1:4], rounds[4:7], strict=True):
        for a, b in zip(x, y, strict=True):
            verify(b, {k: a[k] for k in ("miss_id", "source_id", "seed")}, "C2 与 C6")
    return rounds


def unpack(value, shape):
    n = int(np.prod(shape))
    raw = b64decode(value, validate=True)
    need(len(raw) * 8 == n, "位图长度错误")
    return (
        np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
        .reshape(shape)
        .astype(bool)
    )


def packed(mask):
    return b64encode(np.packbits(mask, bitorder="little")).decode("ascii")


def defined(occupied):
    mask = np.broadcast_to(occupied.repeat(18), SHAPE).copy()
    mask[[1, 3], :, 18:] = False
    return mask


def dependencies(human, occupied, layout, ball=None):
    """占位球节点附在每个槽最后。按节点与帧取并集，多重依赖只记一次。"""
    missing = np.zeros((20, 12, 18), bool)
    missing[:, :, :17] = human
    if ball is not None:
        missing[:, :, 17] = ball[:, None]
    n = missing.reshape(20, 216)
    out = np.zeros(SHAPE, bool)
    out[0, :2] = n
    out[0, 2:] = n | n[:, layout["center"]]
    out[2] = n | n[:, layout["parent"]]
    for motion, base in [(1, out[0, 0]), (3, out[2, 0])]:
        for step in (1, 2):
            out[motion, 2 * step - 2 : 2 * step, :18] = base[:18] | base[step : 18 + step]
    return out & defined(occupied)


def masks(m, layout):
    audit = m["audit"]
    occupied = np.asarray(audit["occupied"])
    remain = unpack(audit["remaining_bits"], POINT_SHAPE)
    need(
        occupied.shape == (12,) and occupied.dtype == bool and not remain[:, ~occupied].any(),
        "剩余缺失位置错误",
    )
    dep = dependencies(remain, occupied, layout)
    verify(
        audit,
        dict(
            ok=True,
            table57_ok=True,
            dependent_bits=packed(dep),
            defined=defined(occupied).reshape(4, 2, -1).sum(-1).tolist(),
            dependent=dep.reshape(4, 2, -1).sum(-1).tolist(),
        ),
        m["token"],
    )
    return occupied, remain, dep


def unseal(path, report, feature):
    path = Path(os.path.abspath(path))
    pin = report["seal"] if feature else report["seals"]["M-B"]["seal"]
    seal = document(path, pin)
    schema = "atsr.ofmr.rmfm.v1" if feature else "atsr.ofmr.recovery.v1"
    n = report["actual"] if feature else report["sealed"]
    verify(
        seal,
        dict(
            schema=schema,
            entry="atsr-predict",
            mode="Verify",
            ok=True,
            actual=n,
            expected=n,
            ticket=report["ticket"],
            prepared_sha256=report["prepared_sha256"],
            version=report["version"],
        ),
        "封存",
    )
    if not feature:
        verify(seal, dict(method="M-B"), "填补方案")
    need(
        path.name == "predictions_frozen.json" and path.parent.parent.name == "runs", "封存位置不符"
    )
    base = path.parents[2]
    prepared = document(base / "prepared.json", report["prepared_sha256"])
    verify(prepared, dict(version=report["version"]), "预备登记")
    name = seal["ticket"]
    need(name == key(Path(name).stem) + ".json", "登记名错误")
    ticket = document(base / "public" / name, prepared["public_sha256"])
    need(
        fp(ticket) == Path(name).stem and ticket["schema"] == schema and ticket["mode"] == "Verify",
        "登记身份错误",
    )
    rows = document(path.with_name("predictions.json"), seal["sha256"])
    index = {r["token"]: r for r in rows}
    need(len(index) == len(rows) == n, "封存重复或缺失")
    expected = [dict(m, group=g["group"]) for g in ticket["groups"] for m in g["members"]]
    for row, want in zip(rows, expected, strict=True):
        verify(row, want, "预测登记")
    return base / "public", path.parent, index


def take(bundle, m, feature=False):
    public, run, index = bundle
    token = key(m["token"])
    row = index[token]
    fields = (
        m["features"]
        if feature
        else {k: m[k] for k in ("token", "position", "group", "sha256", "window_id")}
        | m["methods"]["M-B"]
    )
    need(fp(row) == fp(fields), f"{token} 封存成员替换")
    inp = arrays(public / (token + ".npz"), row["sha256"])
    out = arrays(run / (token + ".npz"), row["result"])
    need(
        arrays_id(inp) == row["state_id" if feature else "window_id"]
        and arrays_id(out) == row["result_id"],
        f"{token} 数组不符",
    )
    return inp, out


def points(m, clean, inp, out):
    obs = clean["observed"]
    artificial = obs & ~inp["observed"]
    missing = inp["explicit_missing"]
    written, remain = out["write"], out["M_remain"]
    need(
        out["scheme"].item() == "M-B"
        and not (artificial & ~missing).any()
        and not (written & remain).any()
        and np.array_equal(written | remain, missing)
        and np.array_equal(out["idx"][:, 1:], np.argwhere(missing)),
        f"{m['token']} 缺失点分组或去重错误",
    )
    verify(
        m,
        dict(
            remaining=int(remain.sum()),
            artificial_remaining=int((remain & artificial).sum()),
            artificial_filled=int((written & artificial).sum()),
            native_remaining=int((remain & ~artificial).sum()),
            native_filled=int((written & ~artificial).sum()),
            ofmr_rows=int(missing.sum()),
            no_endpoints=int(missing.all(axis=0).sum() * len(missing)),
            pad_skipped=bool(inp["reject"]),
        ),
        m["token"],
    )
    return dict(
        remaining=np.argwhere(remain).tolist(),
        artificial_remaining=np.argwhere(remain & artificial).tolist(),
    )


def reference(clean, layout):
    """由 C0 封存原始观测逐项核对 D14 的原始参照。现有特征只读，不重算修复或屏蔽。"""
    xy = clean["raw"]
    obs = clean["observed"] & np.isfinite(xy).all(-1) & (xy != 0).any(-1)
    positions = np.empty((20, 12, 18, 2))
    positions[:, :, :17] = np.where(obs[..., None], xy, 0.0)
    positions[:, :, 17] = clean["ball"][:, None]
    pos = positions.reshape(20, 216, 2).transpose(2, 0, 1)
    target = np.zeros(SHAPE)
    target[0, :2] = pos
    target[0, 2:] = pos - pos[:, :, layout["center"]]
    bone = pos - pos[:, :, layout["parent"]]
    target[2, :2] = bone
    target[2, 2:] = np.arccos(bone / (np.sqrt((bone**2).sum(axis=0)) + 0.0001))
    for motion, base in [(1, pos), (3, bone)]:
        for step in (1, 2):
            target[motion, 2 * step - 2 : 2 * step, :18] = base[:, step : step + 18] - base[:, :18]
    return target, obs


def eligible(artificial, occupied, layout, observed, ball):
    affected = dependencies(artificial, occupied, layout)
    bad_ball = ~np.isfinite(ball).all(1) | (ball == 0).all(1)
    invalid = dependencies(~observed, occupied, layout, bad_ball)
    return affected & ~invalid


def feature_rows(m, layout, bundle, clean=None, source=None):
    inp, out = take(bundle, m, True)
    occupied, remain, dep = masks(m, layout)
    pre, post = out["pre"], out["post"]
    need(
        pre.shape == post.shape == (*SHAPE, 1)
        and pre.dtype == post.dtype == np.float64
        and np.array_equal(occupied, inp["occupied"])
        and np.array_equal(remain, inp["remaining"]),
        f"{m['token']} 构建态精度或掩码不符",
    )
    x, y = pre[..., 0], post[..., 0]
    valid = np.isfinite(x) & np.isfinite(y)
    changed = valid & (np.abs(y - x) > TOL)
    need(
        not (defined(occupied) & ~valid).any()
        and not (changed & ~dep).any()
        and not x[[1, 3], :, 18:].any()
        and not y[[1, 3], :, 18:].any(),
        f"{m['token']} 非有限分量或无关变化",
    )
    verify(m["audit"], dict(changed=changed.reshape(4, 2, -1).sum(-1).tolist()), m["token"])
    result = dict(changed_bits=packed(changed))
    if clean is None or m["condition"] == "C0":
        return result
    ref, observed = reference(clean, layout)
    need(
        np.array_equal(source["ball"], inp["ball"])
        and np.array_equal(clean["ball"], inp["ball"])
        and np.array_equal(source["persons"], clean["persons"])
        and np.array_equal(source["source_frames"], clean["source_frames"]),
        "原始参照片段或球轨迹不符",
    )
    artificial = remain & observed & ~source["observed"]
    use = eligible(artificial, occupied, layout, observed, inp["ball"]) & valid & np.isfinite(ref)
    verify(
        m["bias"],
        dict(
            artificial_remaining_bits=packed(artificial),
            eligible_bits=packed(use),
            reference_id=arrays_id({"clean": ref[..., None]}),
            persons=source["persons"].tolist(),
            source_frames=source["source_frames"].tolist(),
        ),
        m["token"],
    )
    result.update(
        indices=np.argwhere(use).tolist(),
        reference=ref[use].tolist(),
        pre=x[use].tolist(),
        post=y[use].tolist(),
    )
    return result
