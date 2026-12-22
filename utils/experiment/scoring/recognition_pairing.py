"""验封后从真实保存的稀疏记录检查配对。全程不取随机数。"""

import numpy as np

from utils.io import need
from utils.readers.anatomy import COCO
from .. import recognition_table as spec
from ..inputs import manifests, selection, reconstruction, recognition_cases as cases
from ..inputs.build import fingerprint as fp
from ..inputs.paired_checks import equal
from ..inputs.population import offset_plan


AXES = set(reconstruction.AXES) | {"synthetic"}
PAYLOAD = {
    "miss_id": "purpose slots observations regions skipped retries added",
    "off_id": "purpose screening eligible e N zero_reason group pool available bounds attempts points max_selected state shortage attempt_count retries actual actual_rate selected_by_joint",
    "direction_id": "purpose group off_id points failed attempts retries",
}
WEIGHT_FIELDS = {"positive", "excluded_zero", "weights", "weight_sha256"}


def point_coordinates(positions, *, offset):
    lo, hi = (2, 18) if offset else (0, 20)
    for point in positions:
        need(
            type(point) is list
            and len(point) == 3
            and all(type(k) is int for k in point)
            and 0 <= point[0] < 12
            and 0 <= point[1] < len(COCO)
            and lo <= point[2] < hi,
            f"Invalid slot, joint or frame {point}",
        )


def layout(field, v):
    fields = AXES | {field} | set(PAYLOAD[field].split())
    if field == "off_id" and v.get("group") == "weighted":
        fields |= WEIGHT_FIELDS
    need(
        v.keys() == fields and v["synthetic"] is True,
        f"Invalid synthetic {field} schema",
    )
    if field == "off_id":
        point_coordinates(v["points"], offset=True)
        for attempt in v["attempts"]:
            point_coordinates(attempt["order"], offset=True)
    if field == "miss_id":
        point_coordinates(v["added"], offset=False)
        need(
            all(
                set(r) == {"slot", "part", "start", "length", "added"}
                and all(type(r[k]) is int for k in ("slot", "start", "length", "added"))
                and r["length"] == 5
                and 0 <= r["start"] <= 15
                and r["slot"] in v["slots"]
                for r in v["regions"]
            ),
            "Invalid missing regions",
        )
    if field == "direction_id":
        point_coordinates((p["point"] for p in v["points"]), offset=True)
        for point in v["points"]:
            need(
                set(point)
                == set(
                    "order frame point scale attempts attempt_count retries state angle unit landings".split()
                )
                and all(
                    set(a) == {"attempt", "angle", "rejected"}
                    for a in point["attempts"]
                ),
                "Invalid direction fields",
            )


def source(raw, rec, expected):
    need(fp({k: rec[k] for k in AXES}) == fp(expected), "Wrong manifest origin")
    if "miss_id" not in rec:
        return
    slots = np.flatnonzero(raw.occupied).tolist()
    n = len(slots) if rec["purpose"] == "Part-5f" else 0
    need(
        fp(rec["slots"]) == fp(slots)
        and rec["observations"] == int(raw.observed.sum())
        and rec["skipped"] is (not slots)
        and rec["retries"] == 0
        and len(rec["regions"])
        == len({(r["slot"], r["part"]) for r in rec["regions"]})
        == n,
        "Invalid missing roster",
    )


def verify_selection(sel, pop, records, weight):
    # 先按两张独立掩码还原共同池。每次重抽从同一组可选位置开始。
    active = pop["E"].transpose(1, 2, 0).copy()
    for mid in sel["screening"]:
        for pos in records["miss_id"][mid]["added"]:
            active[tuple(pos)] = False
    mass = None
    if weight is not None:
        mass = selection.check_weights(weight, len(COCO))
        active &= mass[None, :, None] > 0
        need(
            sel["positive"] == int(active.sum())
            and sel["excluded_zero"] == sel["pool"]["size"] - int(active.sum()),
            "Wrong positive mass coverage",
        )
    by_joint = np.bincount(
        [j for _, j, _ in sel["points"]], minlength=len(COCO)
    ).tolist()
    n = sel["N"]
    attempts = sel["attempts"]
    need(
        sel["available"] == int(active.sum())
        and fp(sel["selected_by_joint"]) == fp(by_joint)
        and sel["shortage"] == 0
        and sel["max_selected"] == n
        and sel["attempt_count"] == len(attempts)
        and bool(n) == bool(attempts)
        and len(attempts) <= selection.LIMIT
        and sel["retries"] == max(0, len(attempts) - 1)
        and sel["actual_rate"] == (n / sel["e"] if sel["e"] else None),
        "Wrong availability, joint totals or retry counts",
    )
    for i, a in enumerate(attempts, 1):
        order = a["order"]
        probs, left, _ = selection.step_probabilities(active, order, mass, False)
        done = i == len(attempts)
        need(
            (order == sel["points"] if done else len(order) < n and not left.any())
            and fp(a)
            == fp(
                dict(
                    order=order,
                    attempt=i,
                    conditional=probs,
                    shortage=n - len(order),
                    state="accepted" if done else "order_shortfall",
                )
            ),
            f"Invalid selection probabilities or order at attempt {i}",
        )


def validate_records(records):
    need(
        set(records) == {"miss_id", "off_id", "direction_id"},
        "Unexpected sparse records",
    )
    for field, group in records.items():
        for key, value in group.items():
            layout(field, value)
            need(
                key
                == value[field]
                == fp({k: v for k, v in value.items() if k != field}),
                f"Incorrect {field} {key}",
            )


def offsets(x, raw, row, pop, selection_row, directions, weight):
    plan = offset_plan(pop["H"], pop["E"])
    group = selection_row["group"]
    need(
        fp(plan) == fp({k: selection_row[k] for k in plan})
        and selection_row["purpose"] == group + "-points"
        and directions["purpose"] == group + "-directions"
        and selection_row["state"] == ("selected" if plan["N"] else "skipped"),
        "Wrong offset plan or stream",
    )
    if group == "uniform":
        need(
            not {"weights", "weight_sha256"}.intersection(selection_row),
            "Uniform condition used weights",
        )
    else:
        need(
            selection_row["weight_sha256"] == fp(weight)
            and fp(selection_row["weights"])
            == fp(selection.check_weights(weight, len(COCO)).tolist()),
            "Wrong synthetic weights",
        )
    deltas = []
    for p in directions["points"]:
        m, j, t = p["point"]
        dx = x["xy"][t, m, j] - raw.xy[t, m, j]
        deltas.append(
            dict(
                point=[m, j, t],
                scale=p["scale"],
                unit=p["unit"],
                delta=dx.tolist(),
                length=float(np.hypot(*dx)),
            )
        )
    return dict(
        pool=selection_row["pool"],
        count=len(deltas),
        off_id=row["off_id"],
        direction_id=row["direction_id"],
        multiplier=row["multiplier"],
        landings=deltas,
    )


def audit(samples, binding):
    proto = spec.profile()
    cs = spec.conditions(binding["conditions"])
    allowed = {"conditions", "protocol", "records", "windows"}
    if spec.WEIGHTED.intersection(cs):
        allowed.add("weights")
    need(
        set(binding)
        in (allowed, allowed | {"members", "nonce", "proof", "ticket_sha256"}),
        "Unknown private scope",
    )
    need(
        cs == binding["conditions"] and fp(proto) == fp(binding["protocol"]),
        "Wrong protocol or condition order",
    )
    need(
        ("weights" in binding) == bool(spec.WEIGHTED.intersection(cs)),
        "Wrong weight scope",
    )
    records = binding["records"]
    validate_records(records)
    groups = binding["windows"]
    need(
        groups.keys() == spec.scope(cs).keys()
        and all(len(rows) == spec.TEMPLATES for rows in groups.values()),
        "Incomplete template roster",
    )
    n = len(spec.members())
    counts = np.bincount(spec.schedule()["assignment"], minlength=spec.TEMPLATES)
    used: dict[str, set] = {k: set() for k in records}
    observed = set()
    paired = []
    details: dict[str, list] = {}
    for i, origin in enumerate(groups["C0"]):
        original = samples[origin["sample"]]
        raw = cases.clip(original)
        pop = selection.selection_population(raw, COCO)
        shared: dict = {}
        for name, rows in groups.items():
            row = rows[i]
            c, draw = row["condition"], row["draw"]
            expected = cases.base(proto, i, origin["sample"], draw)
            need(
                name == spec.window_name(c, draw)
                and fp({k: row[k] for k in expected}) == fp(expected),
                f"Wrong template or draw at {name}/{i}",
            )
            fields = AXES | {
                "condition",
                "miss_id",
                "sample",
                "observable_id",
                "truth_id",
            }
            if c in manifests.OFFSETS:
                fields |= {"screening", "off_id", "direction_id", "multiplier"}
            if c in spec.WEIGHTED:
                fields.add("weight_sha256")
            need(set(row) == fields, f"Unexpected fields at {name}/{i}")
            for mid in set(row.get("screening", [])) | (
                {row["miss_id"]} if row["miss_id"] else set()
            ):
                source(raw, records["miss_id"][mid], expected)
            if c in spec.WEIGHTED:
                need(
                    row["weight_sha256"] == fp(binding["weights"]),
                    "Wrong weighted input",
                )
            else:
                need("weight_sha256" not in row, "Unexpected weighted input")
            item = samples[row["sample"]]
            need(spec.observable(item) == row["sample"], f"Wrong input at {name}/{i}")
            observed.add(row["sample"])
            for k in ("ball_frames", "joints"):
                equal(k, item[k], original[k])
            if row["miss_id"] is not None:
                used["miss_id"].add(row["miss_id"])
            for field in ("off_id", "direction_id"):
                need(
                    (field in row) == (c in manifests.OFFSETS),
                    "Unexpected offset references",
                )
            # 检查共同池、七档保护、实际写入、原观测、互斥关系和两侧内容身份。
            obs, truth = reconstruction.reconstruct(raw, pop, row, records)
            for k, v in obs.items():
                equal(f"{name}/{i}/{k}", item[k], v)
            if c not in manifests.OFFSETS:
                continue
            ids = row["screening"]
            used["miss_id"].update(ids)
            for field in ("off_id", "direction_id"):
                used[field].add(row[field])
            sel = records["off_id"][row["off_id"]]
            dirs = records["direction_id"][row["direction_id"]]
            source(raw, sel, expected)
            source(raw, dirs, expected)
            verify_selection(
                sel, pop, records, binding.get("weights") if c != "C13" else None
            )
            detail = offsets(
                item,
                raw,
                row,
                pop,
                sel,
                dirs,
                binding.get("weights") if c != "C13" else None,
            )
            details.setdefault(name, []).append(detail)
            need(detail["count"] == int(truth["offset"].sum()), "Offset count differs")
            need(shared.setdefault(draw, ids) == ids, "Different screening mask IDs")
            if c in spec.WEIGHTED:
                pair = (row["off_id"], row["direction_id"])
                need(
                    shared.setdefault((draw, "weighted"), pair) == pair,
                    "Weighted order or directions differ",
                )
        for draw, ids in shared.items():
            if not isinstance(draw, int):
                continue
            for c, mid in zip(("C1", "C2"), ids, strict=True):
                if c in cs:
                    need(
                        groups[spec.window_name(c, draw)][i]["miss_id"] == mid,
                        "Different applied mask",
                    )
            if "C4" in cs and "C13" in cs:
                a, b = [details[spec.window_name(c, draw)][i] for c in ("C4", "C13")]
                need(
                    a["pool"] == b["pool"]
                    and a["count"] == b["count"]
                    and a["multiplier"] == b["multiplier"] == 2,
                    "C4 and C13 differ in pool, count or amplitude",
                )
                paired.append(
                    dict(
                        draw=draw,
                        template=i,
                        members=int(counts[i]),
                        points=a["count"],
                        same_positions={tuple(p["point"]) for p in a["landings"]}
                        == {tuple(p["point"]) for p in b["landings"]},
                    )
                )
    need(
        observed == set(samples) and all(set(records[k]) == used[k] for k in used),
        "Unused or missing references",
    )
    pairs = sum(row["members"] for row in paired)
    need(
        pairs == (3 * n if {"C4", "C13"} <= set(cs) else 0),
        "Missing comparison members",
    )
    return dict(
        pairs=pairs, template_pairs=len(paired), paired=paired, displacements=details
    )
