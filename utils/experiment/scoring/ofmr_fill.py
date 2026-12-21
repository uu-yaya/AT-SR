"""D11。逐人工缺失位置解释共同填补、端点改动与归一化误差。"""

from math import fsum, isfinite
from uuid import uuid4
import numpy as np
from utils.io import need, save, sha
from ..pad_contract import attempt
from . import ofmr_review
from .sor_offsets import direction, stats

CLASSES = ("lower", "same", "higher")


def category(delta):
    return "lower" if delta < -1e-6 else "higher" if delta > 1e-6 else "same"


def changed(vector):
    return bool(np.linalg.norm(vector) > 1e-6)


def scale(value):
    return float(value) if value is not None and isfinite(value) and value > 0 else None


def points(a, b, truth, scales_a, scales_b):
    need(np.array_equal(a["write"], b["write"]), "Different fill masks")
    miss = truth["missing"]
    items = []
    for i, (_, t, p, j) in enumerate(a["idx"].tolist()):
        loc = t, p, j
        if not miss[loc]:
            continue
        written = bool(a["write"][loc])
        sides = a["endpoints"][i].tolist()
        moved = [
            f >= 0 and changed(y - x)
            for f, x, y in zip(sides, a["endpoint_xy"][i], b["endpoint_xy"][i])
        ]
        x, y = a["coordinates"][loc], b["coordinates"][loc]
        ref = truth["reference"][loc]
        sa, sb = scale(scales_a[p]), scale(scales_b[p])
        conflict = written and sa != sb
        ok = written and not conflict and sa is not None
        ea = float(np.linalg.norm(x - ref) / sa) if ok else None
        eb = float(np.linalg.norm(y - ref) / sb) if ok else None
        delta = eb - ea if ea is not None and eb is not None else None
        need(delta is None or isfinite(delta), "Nonfinite fill error")
        items.append(
            dict(
                index=i,
                t=t,
                slot=p,
                joint=j,
                reference=ref.tolist(),
                endpoints=sides,
                weights=a["weights"][i].tolist(),
                moved=moved,
                written=written,
                modified=written and any(moved),
                changed=written and changed(y - x),
                A=x.tolist() if written else None,
                B=y.tolist() if written else None,
                scale_a=sa,
                scale_b=sb,
                conflict=conflict,
                error_a=ea,
                error_b=eb,
                delta=delta,
                category=category(delta) if delta is not None and any(moved) else None,
            )
        )
    need(len(items) == int(miss.sum()), "Incomplete artificial positions")
    return items


def reduce_points(items):
    common = [p for p in items if p["written"]]
    local = [p for p in common if p["modified"]]
    blocked = any(p["conflict"] for p in common)
    r: dict = dict(
        missing=len(items),
        common=len(common),
        modified=len(local),
        changed=sum(p["changed"] for p in common),
        share=len(local) / len(common) if common else None,
        blocked=blocked,
    )
    for name, points in (
        ("A", common),
        ("B", common),
        ("common", common),
        ("local", local),
    ):
        valid = [p for p in points if p["delta"] is not None]
        key = {"A": "error_a", "B": "error_b", "common": "delta", "local": "delta"}[
            name
        ]
        metric = {
            "A": "nme_a",
            "B": "nme_b",
            "common": "delta",
            "local": "local_delta",
        }[name]
        r[name] = len(points)
        r[name + "_valid"] = None if blocked else len(valid)
        r[name + "_invalid"] = None if blocked else len(points) - len(valid)
        r[metric] = (
            fsum(p[key] for p in valid) / len(valid) if valid and not blocked else None
        )
    counts = {c: sum(p["category"] == c for p in local) for c in CLASSES}
    need(blocked or sum(counts.values()) == r["local_valid"], "Local count mismatch")
    r["classes"] = None if blocked else counts
    r["proportions"] = {
        c: n / r["local_valid"] if r["local_valid"] else None for c, n in counts.items()
    }
    r["undefined"] = {
        k: "scale_mismatch" if blocked and k != "share" else "empty_denominator"
        for k, v in r.items()
        if v is None
    }
    return r


def summary(condition, rows):
    blocked = any(r["blocked"] for r in rows)
    out: dict = dict(blocked=blocked, share=stats(rows, lambda r: r["share"]))
    for key in ("missing", "A", "B", "common", "modified", "changed", "local"):
        out[key] = sum(r[key] for r in rows)
        if key in ("A", "B", "common", "local"):
            for suffix in ("_valid", "_invalid"):
                field = key + suffix
                out[field] = None if blocked else sum(r[field] for r in rows)
    for key in ("nme_a", "nme_b", "delta", "local_delta"):
        out[key] = None if blocked else direction(rows, lambda r: r[key])
    if not blocked:
        out["classes"] = {c: sum(r["classes"][c] for r in rows) for c in CLASSES}
        out["proportions"] = {
            c: stats(rows, lambda r: r["proportions"][c]) for c in CLASSES
        }
        need(sum(out["classes"].values()) == out["local_valid"], "Invalid D11 total")
    trend = None
    if condition in ("C7", "C5", "C6"):
        if blocked:
            trend = "blocked"
        else:
            mean = out["delta"]["mean"]
            trend = (
                "undefined"
                if mean is None
                else "lower"
                if mean < 0
                else "higher"
                if mean > 0
                else "equal"
            )
    return dict(out, H8=trend)


def score(runs, binding, output_root=None):
    dest = (output_root or runs[0].parents[1] / "scores") / uuid4().hex
    dest.mkdir(parents=True)
    with attempt(dest, "atsr-score") as rec:
        rec.update(
            schema="atsr.ofmr.D11.v1", verifier=sha(__file__), members=[], conflicts=[]
        )
        selection = ofmr_review.select(runs, binding, rec, "3.1")
        for m, z, r, truth, scales, original, _ in ofmr_review.members(rec, selection):
            items = points(r["M-A"], r["M-B"], truth, scales, original["scales"])
            for x in items:
                x["frame"] = int(z["source_frames"][x["t"]])
                if x["conflict"]:
                    rec["conflicts"].append(
                        dict(
                            token=m["token"],
                            point=x["index"],
                            expected=x["scale_a"],
                            actual=x["scale_b"],
                        )
                    )
            rec["members"].append(dict(m, points=items))
        rounds = []
        for g in selection[3]:
            members = [m for m in rec["members"] if m["group"] == g["group"]]
            rows = [p for m in members for p in m["points"]]
            rounds.append(dict(g, clips=len(members), **reduce_points(rows)))
        rec["rounds"] = rounds
        rec["D11"] = {
            c: summary(c, [r for r in rounds if r["condition"] == c])
            for c in sorted({g["condition"] for g in rounds})
        }
        need(
            not rec["conflicts"],
            "Reference scale mismatch: errors, classes and H8 blocked for affected conditions",
        )
        rec.update(ok=True)
        save(dest / "verification.json", rec)
    return dest / "verification.json"
