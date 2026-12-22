"""只读验收 P3 等数量选择明细，按片段及原槽位独立重排名次。"""

from math import isfinite
from pathlib import Path

from utils.io import need
from ..inputs.build import fingerprint as fp
from ..pad_contract import key
from .presentation_archive import document

TABLE = "equal-budget"
FIGURE = "selection-quality"
CONDITIONS = ("C0", "C3", "C4", "C5", "C6", "C7")
DRAWS = [(c, d) for c in CONDITIONS for d in ([None] if c == "C0" else [1, 2, 3])]
VERSION = "aa96529e01d8d410c3be998c4eb051cbb26d1988e4e60d6a6de52b6b35e969fd"


def verify(obj, where, **fields):
    for k, v in fields.items():
        need(k in obj and fp(obj[k]) == fp(v), f"{where}/{k} 缺失或不符")


def signed(path, digest):
    r = document(path, digest)
    verify(
        r,
        "P3 等量写回",
        schema="atsr.sor.matched.v1",
        entry="atsr-score",
        ok=True,
        scope="synthetic-Verify",
        mode="Verify",
        formal=False,
        stage="matched",
        requested_stage="matched",
    )
    cfg = r["config"]
    verify(
        cfg,
        "选择配置",
        schema="atsr.sor.verify.v1",
        mode="Verify",
        scope=r["scope"],
        split="test",
        purpose="2.3C",
    )
    need(sorted(cfg["conditions"]) == list(CONDITIONS), "要求完整测试条件 C0 及 C3 至 C7")
    versions = {
        k: r[k]
        for k in (
            "scoring_version",
            "implementation",
            "scoring_sha256",
            "anatomy_sha256",
            "topk_scoring_sha256",
        )
    }
    need(fp(versions) == VERSION and r.get("formal_eligible", False) is False, "选择来源版本错误")
    src = r["source"]
    verify(
        src,
        "来源",
        weights=None,
        matrix="d3e30b6ca93040f7aa83c37fc4df7b4698a7b5226e9d45fc447b2318996d9039",
    )
    wb = r["writeback"]
    need(
        set(wb["seals"]) == {"O-FB"}
        and wb["seals"]["O-FB"]["run"] == cfg["writeback_run"]
        and Path(r["details"]).name == "clips.json",
        "写回来源不匹配",
    )
    parent = wb["seals"]["O-FB"]["sha256"]
    for pin in (
        src["batch"]["id"],
        src["batch"]["sha256"],
        src["pad_seal"],
        src["c7_seal"],
        parent,
        wb["writeback_input_sha256"],
        r["public"],
        r["preparation_sha256"],
        r["config_sha256"],
        r["seal_sha256"],
    ):
        key(pin)
    clips = document(Path(path).with_name("clips.json"), r["details_sha256"])
    groups = src["groups"]
    need(
        [(g["condition"], g["draw"]) for g in groups] == DRAWS
        and len({key(g["group"]) for g in groups}) == len(groups)
        and 0 < len(clips) == r["expected"] == r["actual"] == len({key(c["token"]) for c in clips})
        and len(clips) % len(groups) == 0,
        "条件、轮次、成员不全或重复",
    )
    n = len(clips) // len(groups)
    roster = [(c["video"], c["anchor"], key(c["source_id"])) for c in clips[:n]]
    need(roster == sorted(roster) and len({x[:2] for x in roster}) == n, "片段身份错误或重复")
    seeds = {}
    public = []
    for i, g in enumerate(sorted(groups, key=lambda g: g["group"])):
        members = []
        for j, (video, anchor, ref) in enumerate(roster):
            c = clips[n * i + j]
            verify(c, c["token"], **g, video=video, anchor=anchor, source_id=ref, position=j)
            for k in ("topk", "full_id", "input_id", "truth_id"):
                key(c[k])
            seed = c["seed"]
            need(
                seed is None
                if g["draw"] is None
                else type(seed) is int and seed >= 0 and seeds.setdefault(g["draw"], seed) == seed,
                "轮次与种子不符",
            )
            members.append(dict(token=c["token"], position=j, sha256=key(c["sha256"])))
        need(fp(members) == g["group"], "PAD 成员名册不符")
        for m in members:
            m["result"] = key(clips[n * i + m["position"]]["result"])
        public.append(dict(members=members, group=g["group"], expected=n))
    need(
        len(set(seeds.values())) == 3
        and fp(dict(schema="atsr.sor.topk.v1", mode="Verify", parent_sha256=parent, groups=public))
        == r["public"],
        "写回公开登记或种子不符",
    )
    return r, clips, versions


def quality(gain):
    need(isfinite(gain), "非有限误差减少量")
    return "beneficial" if gain > 1e-6 else "harmful" if gain < -1e-6 else "neutral"


def location(row):
    s, j, t = row["key"]
    need(
        all(type(i) is int for i in (s, j, t)) and 0 <= s < 12 and 0 <= j < 17 and 2 <= t <= 17,
        "候选原槽位、关节或帧号错误",
    )
    return s, j, t


def validate(c):
    name = c["token"]
    valid = {}
    places = {}
    ranks = [0] * len(c["ranks"])
    for row in c["candidates"]:
        i = row["alarm_index"]
        loc = location(row)
        need(
            type(i) is int
            and 0 <= i < len(ranks)
            and i not in valid
            and loc not in places
            and all(
                type(row[k]) is bool for k in ("untouched", "evidence", "full", "topk", "modified")
            )
            and type(row["rank"]) is int
            and isfinite(row["score"])
            and (row["evidence"] or (row["rank"] == 0 and row["full"] and row["topk"])),
            name + " 候选行错误",
        )
        valid[i] = row
        places[loc] = i
        ranks[i] = row["rank"]
    need(
        list(valid) == sorted(valid)
        and type(c["untouched"]) is int
        and c["untouched"] >= sum(v["untouched"] for v in valid.values()),
        name + " 候选乱序或未扰动分母不符",
    )
    verify(c, name, ranks=ranks, fallback=[i for i, a in valid.items() if not a["evidence"]])
    for m in ("topk", "full"):
        ids = [i for i, a in valid.items() if a[m]]
        verify(
            c, name, **{m + "_rows": ids, m + "_changes": sum(valid[i]["modified"] for i in ids)}
        )
    offsets = set()
    alarms = []
    common = []
    need(c["condition"] != "C0" or not c["offsets"], name + " 原始条件出现偏移")
    for row in c["offsets"]:
        i = row["alarm_index"]
        loc = location(row)
        before, after = (row[k + "_error"] for k in ("input", "all"))
        need(
            loc not in offsets
            and (i is None or type(i) is int and 0 <= i < len(ranks))
            and all(isfinite(x) and x >= 0 for x in (before, after, row["scale"]))
            and row["scale"] > 0,
            name + " 偏移行错误",
        )
        offsets.add(loc)
        if i is not None:
            alarms.append(i)
        candidate = valid.get(i)
        if candidate is None:
            need(loc not in places and after == before, name + " 无候选时不应改变误差")
            label = "missed" if i is None else "no_candidate"
            need(
                row["state"]
                in (
                    ("undecidable", "nonpeak", "below_threshold")
                    if i is None
                    else ("no_candidate",)
                ),
                name + " 未修复终态错误",
            )
            verify(
                row,
                name,
                quality=label,
                accepted=False,
                modified=False,
                no_evidence_direct=False,
                gain=None,
                full_error=before,
            )
        else:
            need(places.get(loc) == i and not candidate["untouched"], name + " 偏移与候选未对齐")
            accepted = candidate["full"]
            changed = accepted and candidate["modified"]
            gain = before - after
            evidence = candidate["evidence"]
            if evidence:
                common.append(i)
            state = "rejected" if not accepted else "unchanged" if not changed else quality(gain)
            verify(
                row,
                name,
                quality=quality(gain) if evidence else "no_evidence",
                state=state,
                accepted=accepted,
                modified=changed,
                no_evidence_direct=not evidence,
                gain=gain,
                full_error=after if accepted else before,
            )
    need(
        alarms == sorted(set(alarms))
        and common == [i for i, a in valid.items() if a["evidence"] and not a["untouched"]]
        and all((loc in offsets) != valid[i]["untouched"] for loc, i in places.items()),
        name + " 评价集合不符",
    )
    verify(c, name, poffsel=common)


def budget(clips):
    order = []
    fixed = 0
    accepted = 0
    by_id = {}
    for c in clips:
        for a in c["candidates"]:
            if a["evidence"]:
                s, j, t = a["key"]
                pos, i = c["position"], a["alarm_index"]
                order.append((pos, i, a["score"], s, t, j))
                by_id[pos, i] = a
                accepted += a["full"]
            else:
                fixed += 1
    # position 已按视频、标注帧升序校验。同分时最后依次按原槽位、窗口帧、关节。
    order.sort(key=lambda row: (-row[2], row[0], *row[3:]))
    for rank, (pos, i, *_) in enumerate(order, 1):
        verify(by_id[pos, i], f"排序位置 {pos}/{i}", rank=rank, topk=rank <= accepted)
    return dict(
        N=len(order), M=fixed, K=accepted, accepted=accepted + fixed, order_sha256=fp(order)
    )
