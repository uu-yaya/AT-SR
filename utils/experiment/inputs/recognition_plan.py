"""V01。按实际依赖查询指定比较，缺件不作为已成功的引用。"""

from pathlib import Path

from utils.io import save, sha, need
from .. import recognition_contract as rc
from .build import fingerprint


def inspect(request, previous=None, previous_sha256=None):
    rows = rc.expand(request)
    entries = rc.index(previous, previous_sha256)
    reused, missing, blocked = [], [], {}
    for name, item in rows.items():
        if name not in entries:
            missing.append(name)
            continue
        try:
            rc.load_piece(item, entries[name])
        except (ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
            blocked[name] = str(exc)
        else:
            reused.append(name)
    catalog = rc.groups(rc.config())
    references = {
        q: [
            k
            for k, row in rows.items()
            if (row["method"], row["condition"]) in catalog[q]
        ]
        for q in sorted(set(request))
    }
    affected = {
        k: sorted(
            q
            for q in set(request)
            if (rows[k]["method"], rows[k]["condition"]) in catalog[q]
        )
        for k in blocked
    }
    return dict(
        request=sorted(set(request)),
        references=references,
        aliases={"Unrepaired:C0": "Clean-Ref:C0"} if "Clean-Ref:C0" in rows else {},
        contract=rc.contract(),
        pieces=rows,
        ordered=list(rows),
        members=rc.roster(),
        members_id=fingerprint([rows, rc.roster()]),
        prior=None if previous is None else str(previous.absolute()),
        prior_sha256=previous_sha256,
        reusable=reused,
        missing=missing,
        blocked=blocked,
        affected=affected,
        can_continue=sorted(set(request) - {q for qs in affected.values() for q in qs}),
    )


def prepare(*, out, request=None, previous=None, previous_sha256=None):
    plan = inspect(["all"] if request is None else request, previous, previous_sha256)
    path = out / "plan.json"
    save(path, plan)
    return dict(
        plan=str(path),
        plan_sha256=sha(path),
        groups=len(plan["pieces"]),
        members=len(plan["pieces"]) * len(plan["members"]),
        members_id=plan["members_id"],
        **{
            k: plan[k]
            for k in ("reusable", "missing", "blocked", "affected", "can_continue")
        },
    )


def verify(plan):
    previous = Path(plan["prior"]) if plan["prior"] is not None else None
    expected = inspect(plan["request"], previous, plan["prior_sha256"])
    need(
        fingerprint(plan) == fingerprint(expected),
        "Stale plan or member identity/order",
    )
    return rc.index(previous, plan["prior_sha256"])
