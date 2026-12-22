"""P3 2.3B 测试划分。只读核验全窗配对和偏移校正后的两种写回，不接收验证阈值表。"""

from pathlib import Path
from math import isfinite
import numpy as np

from utils.io import need
from ..inputs.build import fingerprint as fp
from ..pad_contract import arrays, arrays_id, key
from .presentation_archive import document

TABLE = "writeback-effect"
FIGURE = "offset-states"
SCHEMA = "atsr.sor.stage.v1"
PUBLIC = "atsr.sor.groups.v1"
CONDITIONS = ("C0", "C3", "C4", "C5", "C6", "C7")
DRAWS = [(c, d) for c in CONDITIONS for d in ([None] if c == "C0" else [1, 2, 3])]
STATES = (
    "undecidable",
    "nonpeak",
    "below_threshold",
    "no_candidate",
    "rejected",
    "unchanged",
    "beneficial",
    "neutral",
    "harmful",
)
CODE = "c01bf1d29406a27d6fd47a16202801a6d133b70867561235d9512238c2174640"
PREDICT = "0981f07c1dc67042d89b1349f92880eaacee502c198d6fa5d254915ecd663f05"
PAD = "30894f84201f95f37cd01427144eed00ee25f210a969a622a7253c0719572154"
PREP = "e1fc80a3830ab52be65de4daa0056f626998d73e9d6084720f76640566bc5ae7"
EPS = 1e-6


def verify(obj, where, **expected):
    for k, v in expected.items():
        need(k in obj and fp(obj[k]) == fp(v), f"{where}/{k} 缺失或不符")


def receipt(path, digest):
    r = document(path, digest)
    verify(
        r,
        "写回签收",
        schema=SCHEMA,
        entry="atsr-score",
        mode="Verify",
        ok=True,
        formal=False,
        scope="synthetic-Verify",
        stage="writeback",
    )
    cfg = r["config"]
    verify(
        cfg,
        "测试用途",
        schema="atsr.sor.verify.v1",
        purpose="2.3B",
        mode="Verify",
        scope=r["scope"],
        split="test",
    )
    hashes = {
        k: v
        for k, v in r.items()
        if k.endswith("_sha256") and k not in ("config_sha256", "details_sha256")
    }
    need(
        fp(dict(hashes, implementation=r["implementation"])) == CODE
        and r.get("formal_eligible", False) is False
        and sorted(cfg["conditions"]) == list(CONDITIONS),
        "写回版本或测试范围不符",
    )
    src = r["source"]
    verify(
        src,
        "写回来源",
        weights=None,
        matrix="d3e30b6ca93040f7aa83c37fc4df7b4698a7b5226e9d45fc447b2318996d9039",
    )
    need(set(r["seals"]) == {"O-FB"} and Path(r["details"]).name == "clips.json", "写回来源错误")
    for pin in (
        src["batch"]["id"],
        src["batch"]["sha256"],
        src["pad_seal"],
        src["c7_seal"],
        r["public"],
        r["config_sha256"],
        r["seals"]["O-FB"]["sha256"],
    ):
        key(pin)
    clips = document(Path(path).with_name("clips.json"), r["details_sha256"])
    groups = src["groups"]
    need(
        [(g["condition"], g["draw"]) for g in groups] == DRAWS
        and len({key(g["group"]) for g in groups}) == len(groups)
        and 0 < len(clips) == r["actual"] == len({key(c["token"]) for c in clips})
        and len(clips) % len(groups) == 0,
        "写回条件、组号或成员缺失、重复",
    )
    n = len(clips) // len(groups)
    roster = [(c["video"], c["anchor"], key(c["source_id"])) for c in clips[:n]]
    need(roster == sorted(roster) and len(set(x[:2] for x in roster)) == n, "原始片段乱序或重复")
    public = []
    seeds = {}
    for i, g in enumerate(sorted(groups, key=lambda g: g["group"])):
        members = []
        for j, (v, a, s) in enumerate(roster):
            c = clips[i * n + j]
            verify(c, c["token"], video=v, anchor=a, source_id=s, position=j, **g)
            seed = c["seed"]
            d = g["draw"]
            need(
                seed is None
                if d is None
                else type(seed) is int and seed >= 0 and seeds.setdefault(d, seed) == seed,
                "同轮种子不符",
            )
            for k in ("input_id", "truth_id", "full_id"):
                key(c[k])
            members.append(dict(position=j, token=c["token"], sha256=key(c["pad_sha256"])))
        need(fp(members) == g["group"], "组内 PAD 来源或次序不符")
        public.append(dict(members=members, expected=n, group=g["group"]))
    need(
        len(set(seeds.values())) == 3
        and fp(dict(schema=PUBLIC, mode="Verify", groups=public)) == r["public"],
        "公开登记或种子不符",
    )
    return r, clips, hashes


def terminal(can, peak, alarm, available, accepted, modified, gain):
    for state, passed in zip(
        STATES[:6], (can, peak, alarm, available, accepted, modified), strict=True
    ):
        if not passed:
            return state
    need(gain is not None and isfinite(gain), "缺少接受后误差减少量")
    return "beneficial" if gain > EPS else "harmful" if gain < -EPS else "neutral"


def validate(c):
    token = c["token"]
    need(
        all(type(c[k]) is int and c[k] >= 0 for k in ("N", "M", "K", "valid", "untouched"))
        and c["K"] <= c["N"]
        and c["valid"] == c["N"] + c["M"]
        and set(c["methods"]) == {"all", "full"},
        token + " 候选数错误",
    )
    seen = set()
    indices = []
    need(c["condition"] != "C0" or not c["points"], token + " C0 不得有人工偏移")
    for p in c["points"]:
        slot, j, t = p["key"]
        idx = p["alarm_index"]
        state = p["state"]
        before, all_err, after = (p[k + "_error"] for k in ("input", "all", "full"))
        accepted, changed, direct = (p[k] for k in ("accepted", "modified", "no_evidence_direct"))
        gain = p["gain"]
        need(
            state in STATES
            and all(type(x) is int for x in (slot, j, t))
            and 0 <= slot < 12
            and 0 <= j < 17
            and 2 <= t <= 17
            and all(type(x) is bool for x in (accepted, changed, direct))
            and all(
                type(x) in (float, int) and isfinite(x) and x >= 0
                for x in (before, all_err, after, p["scale"])
            )
            and p["scale"] > 0
            and (not changed or accepted)
            and (not direct or accepted)
            and (idx is None) == (state in STATES[:3])
            and (gain is None) == (state in STATES[:4])
            and (gain is not None or not accepted)
            and after == (all_err if accepted else before)
            and (gain == before - all_err if gain is not None else before == all_err),
            token + " 偏移点身份、误差或写回状态错误",
        )
        if idx is not None:
            need(
                type(idx) is int
                and idx >= 0
                and terminal(True, True, True, gain is not None, accepted, changed, gain) == state,
                token + " 终态与判定不符",
            )
            indices.append(idx)
        seen.add((slot, j, t))
    need(
        len(seen) == len(c["points"]) and indices == sorted(set(indices)), token + " 偏移或报警重复"
    )
    modified = {}
    for k, count in (("all", c["valid"]), ("full", c["K"] + c["M"])):
        info = c["methods"][k]
        rows = info["positions"]
        verify(info, token + " " + k, accepted=count, modified=len(rows))
        ids = [row["alarm_index"] for row in rows]
        coords = {(row["slot"], row["joint"], row["frame"]) for row in rows}
        need(
            len(coords) == len(rows) <= min(count, c["untouched"])
            and not coords & seen
            and ids == sorted(set(ids))
            and not set(ids) & set(indices)
            and all(0 <= s < 12 and 0 <= j < 17 and 0 <= t < 20 for s, j, t in coords)
            and all(isfinite(row["distance"]) and row["distance"] > EPS for row in rows),
            token + " 未扰动修改位置或数量不符",
        )
        modified[k] = {i: row for i, row in zip(ids, rows, strict=True)}
    need(
        all(modified["all"].get(i) == v for i, v in modified["full"].items()),
        token + " 完整方案额外修改",
    )


def unseal(path, report, clips):
    path = Path(path).absolute()
    info = report["seals"]["O-FB"]
    seal = document(path, info["sha256"])
    verify(
        seal,
        "写回封存",
        entry="atsr-predict",
        schema=SCHEMA,
        mode="Verify",
        ok=True,
        stage="writeback",
        method="O-FB",
        actual=len(clips),
        expected=len(clips),
        public=report["public"],
        run=Path(info["run"]).name,
    )
    need(
        fp(seal["version"]) == PREDICT
        and fp(seal["detector"]) == PAD
        and path.name == "predictions_frozen.json"
        and path.parent.parent.name == "runs",
        "写回封存版本或目录不符",
    )
    base = path.parents[2]
    prep = document(base / "prepared.json", seal["preparation_sha256"])
    verify(prep, "写回准备", schema=PUBLIC, public=report["public"], detector=seal["detector"])
    need(fp(prep["implementation"]) == PREP, "写回准备版本错误")
    index = {}
    for c, row in zip(
        clips, document(path.with_name("predictions.json"), seal["sha256"]), strict=True
    ):
        verify(
            row,
            c["token"],
            token=c["token"],
            position=c["position"],
            group=c["group"],
            sha256=c["pad_sha256"],
        )
        index[c["token"]] = key(row["result"])
    return base / "public", path.parent, index, seal["detector"]["parameters"]["threshold"]


def public(folder, c):
    z = arrays(folder / (c["token"] + ".npz"), c["pad_sha256"])
    need(
        z["token"].item() == c["token"]
        and z["scheme"].item() == "B"
        and int(z["anchor"]) == c["anchor"]
        and np.array_equal(z["source_frames"], np.arange(20) + c["anchor"] - 10)
        and len(set(z["persons"])) == 12
        and np.array_equal(z["joints"], np.arange(17)),
        c["token"] + " 公开输入错误",
    )
    return z


def reference_scale(z, p):
    xy = z["raw"][:, p].astype(float)
    valid = z["observed"][:, p, [5, 6, 11, 12]].all(1)
    lengths = np.linalg.norm((xy[:, 5] + xy[:, 6]) * 0.5 - (xy[:, 11] + xy[:, 12]) * 0.5, axis=1)
    keep = valid & np.isfinite(lengths) & (lengths > 0)
    need(keep.any(), "缺少原始尺度")
    return float(np.median(lengths[keep]))


def inspect(bundle, c, ref):
    folder, run, index, tau = bundle
    token = c["token"]
    z = public(folder, c)
    out = arrays(run / (token + ".npz"), index[token])
    full = {
        k: x
        for k, x in out.items()
        if k not in ("token", "method", "all_accepted", "all_changed", "all_after_offsets")
    }
    verify(c, token, full_id=fp([token, c["pad_sha256"], arrays_id(full)]))
    obs = z["observed"]
    raw = z["raw"]
    alarm = np.zeros_like(obs)
    alarm[2:18] = z["alarm"]
    idx = np.argwhere(alarm)
    need(
        out["token"].item() == token
        and out["method"].item() == "O-FB"
        and out["scheme"].item() == "full"
        and np.array_equal(out["idx"][:, 1:], idx)
        and not out["idx"][:, 0].any()
        and np.array_equal(out["observed"], obs)
        and np.array_equal(z["persons"], ref["persons"])
        and np.array_equal(out["observed_xy"], raw[alarm])
        and not (obs & ~ref["observed"]).any(),
        token + " 写回身份或报警索引错误",
    )
    offset = obs & (raw != ref["raw"]).any(-1)
    untouched = obs & ~offset
    verify(
        c,
        token,
        untouched=int(untouched.sum()),
        N=int(out["has_evidence"].sum()),
        K=int((out["has_evidence"] & out["decision"]).sum()),
        M=int((out["available"] & ~out["has_evidence"]).sum()),
    )
    lookup = {tuple(loc): i for i, loc in enumerate(idx.tolist())}
    methods = {}
    for k, prefix in (("all", "all_"), ("full", "")):
        accept = out[prefix + "accepted"]
        post = out[prefix + "after_offsets"]
        moving = np.linalg.norm(post - raw, axis=-1)
        changed = moving > EPS
        need(
            not (accept & ~alarm).any()
            and np.array_equal(accept[alarm], out["available" if k == "all" else "decision"])
            and np.array_equal(post[~accept], raw[~accept], equal_nan=True)
            and np.array_equal(post[accept], out["candidate_xy"][accept[alarm]])
            and np.array_equal(changed, out[prefix + "changed"]),
            token + " 实际写回、未动位置或掩码错误",
        )
        positions = [
            dict(
                alarm_index=lookup[t, p, j],
                frame=t,
                slot=int(z["persons"][p]),
                joint=j,
                distance=float(moving[t, p, j]),
            )
            for t, p, j in np.argwhere(untouched & changed).tolist()
        ]
        verify(c["methods"][k], token, accepted=int(accept.sum()), positions=positions)
        methods[k] = post
    scales = {}
    checked = []
    for row, (t, p, j) in zip(c["points"], np.argwhere(offset).tolist(), strict=True):
        i = lookup.get((t, p, j))
        loc = t, p, j
        centre = t - 2, p, j
        can = bool(z["can"][centre])
        peak = bool(z["peak"][centre])
        above = can and z["score"][centre] > tau
        need((i is not None) == bool(peak and above), token + " 报警阈值不符")
        if p not in scales:
            scales[p] = reference_scale(ref, p)
        error = {
            k + "_error": float(np.linalg.norm((x[loc] - ref["raw"][loc])[None], axis=-1)[0])
            / scales[p]
            for k, x in dict(input=raw, **methods).items()
        }
        valid = i is not None and bool(out["available"][i])
        gain = error["input_error"] - error["all_error"] if valid else None
        accepted = bool(out["accepted"][loc])
        changed = bool(out["changed"][loc])
        state = terminal(can, peak, above, valid, accepted, changed, gain)
        verify(
            row,
            token,
            key=[int(z["persons"][p]), j, t],
            state=state,
            alarm_index=i,
            accepted=accepted,
            modified=changed,
            no_evidence_direct=valid and not bool(out["has_evidence"][i]),
            scale=scales[p],
            gain=gain,
            **error,
        )
        checked.append(
            dict(
                key=row["key"],
                reference=ref["raw"][loc].tolist(),
                input=raw[loc].tolist(),
                all=methods["all"][loc].tolist(),
                full=methods["full"][loc].tolist(),
                can=can,
                peak=peak,
                above=bool(above),
                available=valid,
                change=changed,
                state=state,
            )
        )
    return dict(reference_token=str(ref["token"].item()), points=checked)
