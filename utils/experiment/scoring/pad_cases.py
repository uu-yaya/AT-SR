"""图 D1(e)。在验封后从 D1(c)、D1(d) 的同批位置复选，不跨轮取中位数。"""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import isfinite
from pathlib import Path

from utils.io import need, sha
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from . import pad_case_trace as trace
from ..inputs.batch_records import versions

IDENTITY = (
    "token",
    "split",
    "video",
    "anchor",
    "sample",
    "condition",
    "draw",
    "seed",
    "source_id",
    "input_id",
    "observable_id",
    "truth_id",
)
TRANSFERS = {
    (0, 2): "recovered_hit",
    (0, 1): "recovered_missed",
    (2, 0): "loss",
    (2, 1): "loss",
}
GROUPS = {
    "recovered_hit": ("alarm",),
    "recovered_missed": ("nonpeak", "below"),
    "loss": ("undecidable", "nonpeak", "below"),
    "added": ("alarm",),
}
REASONS = ("window", "scale", "scores")
OFFSETS = ("C5", "C6")
ORDER = ("video", "anchor", "person", "joint", "frame", "condition_number")


@dataclass(frozen=True, slots=True)
class Point:
    token: str
    index: int
    key: tuple[int, int, int, int, int, int]
    draw: int | None
    group: str
    reason: str | None
    score: float | None


def choose(kind, points, conditions, threshold):
    """数据完备性由评分入口先验。分组顺序与六键均不依赖成员遍历顺序。"""
    groups = GROUPS[kind]
    scope = sorted(c for c in conditions if kind == "added" or c in OFFSETS)
    schedule = versions(scope)
    batches: dict[int, list[Point]] = defaultdict(list)
    seen = set()
    for p in points:
        c = f"C{p.key[-1]}"
        batch = p.draw or 1
        need(
            (c, p.draw) in schedule and p.group in groups,
            "Unexpected case group or round",
        )
        need((batch, p.key) not in seen, "Duplicate case position")
        seen.add((batch, p.key))
        if p.group == "undecidable":
            need(p.reason in REASONS and p.score is None, "Invalid undecidable reason")
        else:
            need(
                p.reason is None
                and p.score is not None
                and isfinite(p.score)
                and (p.group != "alarm" or p.score > threshold)
                and (p.group != "below" or p.score <= threshold),
                "Invalid case score",
            )
        batches[batch].append(p)

    log: list[dict] = []
    for i in (1, 2, 3):
        pool = batches[i]
        sizes = Counter(p.key[-1] for p in pool)
        counts = Counter(p.group for p in pool)
        reasons = Counter(p.reason for p in pool)
        log.append(
            dict(
                batch=i,
                count=len(pool),
                versions=[
                    dict(condition=c, draw=d, count=sizes[int(c[1:])])
                    for c, d in schedule
                    if (d or 1) == i
                ],
                groups={g: counts[g] for g in groups},
                reasons={r: reasons[r] for r in REASONS}
                if "undecidable" in groups
                else {},
            )
        )
    first = next((v for v in log if v["count"]), None)
    if not first:
        return dict(
            state="no_case" if scope else "not_run",
            batches=log,
            first_batch=None,
            chosen=None,
        )

    group = max(groups, key=first["groups"].__getitem__)
    pool = [p for p in batches[first["batch"]] if p.group == group]
    middle = None
    if group == "undecidable":
        reason = max(REASONS, key=first["reasons"].__getitem__)
        tied = [p for p in pool if p.reason == reason]
    else:
        # 用封存的二进制值精确求差。中间两项到中位数必定等距，不比较舍入后的差。
        tau = Fraction(threshold)
        values = []
        for item in pool:
            if item.score is None:
                raise ValueError("Missing score in decidable group")
            values.append(abs(Fraction(item.score) - tau))
        ordered = sorted(values)
        lo, hi = ordered[(len(pool) - 1) // 2], ordered[len(pool) // 2]
        middle = (lo + hi) / 2
        tied = [p for p, v in zip(pool, values, strict=True) if v in (lo, hi)]
    winner = min(tied, key=lambda p: p.key)
    return dict(
        state="selected",
        first_batch=first["batch"],
        batches=log,
        median=float(middle) if middle is not None else None,
        median_exact=str(middle) if middle is not None else None,
        tied=len(tied),
        chosen=dict(asdict(winner), key=list(winner.key)),
    )


def candidates(member, data, threshold):
    """每个索引指向当前成员已复核的九格位置或未扰动点变动位置。"""
    a, b = data["A"], data["B"]
    for z in (a, b):
        trace.check_scores(z, threshold)
    slots = {int(slot): p for p, slot in enumerate(b["persons"])}
    details = member["analysis"]
    for n, (t, _, slot, j, x, y, _) in enumerate(details["transitions"] or ()):
        kind = TRANSFERS.get((x, y))
        if kind is None:
            continue
        loc = t - 2, slots[slot], j
        if y == 0:
            yield [kind, n, "undecidable", trace.reason(b, loc), None]
        else:
            group = "alarm" if y == 2 else ("below" if b["peak"][loc] else "nonpeak")
            yield [kind, n, group, None, float(b["score"][loc])]
    for n, row in enumerate(details["alarms"]["changes"]):
        if row["change"] == "added":
            loc = row["frame"] - 2, slots[row["person"]], row["joint"]
            yield ["added", n, "alarm", None, float(b["score"][loc])]


def source(member, kind, index):
    detail = member["analysis"]
    if kind == "added":
        point = detail["alarms"]["changes"][index]
        return point, (point["person"], point["joint"], point["frame"])
    pos = detail["transitions"][index]
    return pos, (pos[2], pos[3], pos[0])


def verify_candidates(member, b):
    """从已核对的两张明细表反查候选。每条适用的源行应恰好出现一次。"""
    detail = member["analysis"]
    expected = {
        (kind, i)
        for i, row in enumerate(detail["transitions"] or ())
        if (kind := TRANSFERS.get((row[4], row[5]))) is not None
    }
    expected.update(
        ("added", i)
        for i, row in enumerate(detail["alarms"]["changes"])
        if row["change"] == "added"
    )
    need(len(detail["cases"]) == len(expected), "Case count differs from source rows")
    slots = {int(s): p for p, s in enumerate(b["persons"])}
    for row in detail["cases"]:
        kind, i = row[:2]
        need(
            type(i) is int and (kind, i) in expected,
            f"Case source mismatch at {kind}[{i}]",
        )
        expected.remove((kind, i))
        _, (person, j, t) = source(member, kind, i)
        loc = t - 2, slots[person], j
        if b["can"][loc]:
            decision = (
                "alarm" if b["alarm"][loc] else "below" if b["peak"][loc] else "nonpeak"
            )
            fields = [decision, None, float(b["score"][loc])]
        else:
            fields = ["undecidable", trace.reason(b, loc), None]
        compare(f"Case candidate {kind}[{i}]", row[2:], fields)


def verify_choice(kind, result, points):
    chosen = result["chosen"]
    if not points:
        need(chosen is None, f"Case without candidates for {kind}")
        return
    need(
        chosen is not None and result["state"] == "selected", f"Case missing for {kind}"
    )
    first = min(p.draw or 1 for p in points)
    compare("Case first batch", result["first_batch"], first)
    point = next(
        (
            p
            for p in points
            if (p.draw or 1) == first
            and p.token == chosen["token"]
            and p.index == chosen["index"]
        ),
        None,
    )
    if point is None:
        raise ValueError(f"Case index not in {kind} batch {first}")
    compare(
        f"Case identity for {kind}", chosen, dict(asdict(point), key=list(point.key))
    )


def check_counts(results, tables):
    """每个版本的候选数须独立还原 D1(c) 对应格或 D1(d) 新增数。"""
    counts: dict[str, dict[tuple[str, int | None], int]] = {k: {} for k in GROUPS}
    for row in tables["transitions"]["rounds"]:
        version = row["condition"], row["draw"]
        for kind in ("recovered_hit", "recovered_missed", "loss"):
            counts[kind][version] = row[kind]
    for row in tables["alarms"]["rounds"]:
        counts["added"][row["condition"], row["draw"]] = row["total"]["added"]
    for kind, report in results.items():
        actual = {
            (v["condition"], v["draw"]): v["count"]
            for batch in report["batches"]
            for v in batch["versions"]
        }
        need(actual == counts[kind], f"Case count differs from source table for {kind}")


def binding(m):
    return fingerprint([m[k] for k in (*IDENTITY, "analysis", "predictions")])


class Cases:
    def __init__(self, record):
        self.record = record
        self.digests: dict[str, str] = {}
        for path in (__file__, trace.__file__):
            record["implementation"][Path(path).name] = sha(path)

    def add(self, member, data):
        threshold = self.record["runs"]["B"]["detector"]["parameters"]["threshold"]
        member["analysis"]["cases"] = list(candidates(member, data, threshold))
        verify_candidates(member, data["B"])
        self.digests[member["token"]] = binding(member)

    def export(self, members, conditions, reload_pair, tables):
        record = self.record
        tau = record["runs"]["B"]["detector"]["parameters"]["threshold"]
        rule = dict(
            schema="atsr.pad.d1e.v1",
            threshold=tau,
            groups=GROUPS,
            reasons=REASONS,
            order=ORDER,
            offset_conditions=OFFSETS,
            transfers=[[a, b, kind] for (a, b), kind in TRANSFERS.items()],
            added="D1(d) added",
            batches="first nonempty, pool conditions; C0 only in batch 1",
            ranking="largest group in listed order; exact median of abs(B - threshold); first key on ties",
            implementation={
                name: record["implementation"][name]
                for name in (
                    "pad_cases.py",
                    "pad_case_trace.py",
                    "pad_transitions.py",
                    "pad_alarms.py",
                    "pad_reports.py",
                )
            },
        )
        rule_id = fingerprint(rule)
        record["rule_id"] = rule_id
        points: dict[str, list[Point]] = {k: [] for k in GROUPS}
        index = {}
        for m in members:
            token = m["token"]
            need(
                binding(m) == self.digests.get(token), f"Case source changed at {token}"
            )
            index[token] = m
            for kind, n, group, why, score in m["analysis"]["cases"]:
                _, (p, j, t) = source(m, kind, n)
                key = (m["video"], m["anchor"], p, j, t, int(m["condition"][1:]))
                points[kind].append(Point(token, n, key, m["draw"], group, why, score))
        results = {
            kind: choose(kind, items, conditions, tau) for kind, items in points.items()
        }
        check_counts(results, tables)
        for kind, result in results.items():
            verify_choice(kind, result, points[kind])
            chosen = result["chosen"]
            if chosen is None:
                continue
            token = chosen["token"]
            m = index[token]
            pos, (p, j, t) = source(m, kind, chosen["index"])
            record["current_case"] = dict(
                kind=kind, token=token, person=p, joint=j, frame=t
            )
            # 仅重读入选位置所属成员，并沿用验封时的摘要及仍持锁的 P0 登记。
            data, truth = reload_pair(token)
            checked = trace.describe(data, truth, p, j, t, tau)
            trace.verify(checked, data["B"], truth, p, j, t)
            side = checked["B"]
            compare(
                "Case source frame",
                checked["source_frame"],
                pos["source_frame"] if kind == "added" else pos[1],
            )
            compare("Case group", side["decision"], chosen["reason"] or chosen["group"])
            if side["can"]:
                compare("Case score", side["scores"][1]["score"], chosen["score"])
            result.update(
                member={k: m[k] for k in (*IDENTITY, "predictions")},
                table="D1(d)" if kind == "added" else "D1(c)",
                source=pos,
                case=checked,
            )
            record.pop("current_case")
        return dict(
            rule=rule,
            rule_id=rule_id,
            scope=record["scope"],
            batch_id=record["batch"]["id"],
            conditions=sorted(conditions),
            candidate_fields=["class", "source_index", "group", "reason", "B_score"],
            classes=results,
        )
