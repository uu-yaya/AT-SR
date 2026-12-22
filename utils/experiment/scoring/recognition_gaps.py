"""表 59(b) 的 C1/C2。原始相邻对与运动标量使用不同的有效范围。"""

from math import fsum
import numpy as np
from mpgcn.dataset.atsr_feeders.volleyball import build_features
from utils.io import need
from .. import recognition_contract as rc
from ..inputs.paired_checks import equal
from . import rmfm
from .rmfm_bias import reference
from .rmfm_counts import packed, LABELS
from .recognition_states import fraction


def pairs(original, x, xy, valid):
    seen = original["observed"]
    ok = seen[:-1] & seen[1:]
    a, b = x["observed"][:-1], x["observed"][1:]
    groups = {"enter": a & ~b, "inside": ~a & ~b, "leave": ~a & b, "other": a & b}
    coords = {
        "clean": (original["xy"], seen),
        "raw": (x["xy"], x["observed"]),
        "full": (xy, valid),
    }
    lengths = {
        k: np.linalg.norm(np.diff(np.where(v[..., None], y, 0.0), axis=0), axis=-1)
        for k, (y, v) in coords.items()
    }
    remaining = ~(valid[:-1] & valid[1:])
    total = int(ok.sum())
    results = {}
    for label, mask in groups.items():
        domain = ok & mask
        n = int(domain.sum())
        results[label] = dict(
            indices=np.argwhere(domain).tolist(),
            n=n,
            proportion=fraction(n, total),
            unfilled=int((domain & remaining).sum()),
            remaining=np.argwhere(domain & remaining).tolist(),
            displacement_px={k: v[domain].tolist() for k, v in lengths.items()},
        )
    need(sum(v["n"] for v in results.values()) == total, "Adjacent pair count differs")
    return dict(total=total, groups=results)


def metrics(values, clean):
    return ratio(
        len(values), float(np.square(values).sum()), float(np.abs(values - clean).sum())
    )


def ratio(n, square, error):
    return dict(
        n=n,
        square=square,
        absolute=error,
        mae=error / n if n else None,
        reason=None if n else "empty group",
    )


def ratios(states):
    for v in states.values():
        h, p = v["hit"], v["pair"]
        v["affected"] = fraction(h["n"], p["n"])
        v["energy"] = fraction(h["square"], p["square"])
    return states


def motions(original, raw, mask, full):
    ball = raw["ball"][10:30]
    seen = original["observed"]
    occupied = original["occupied"]
    clean = reference(dict(reference=original["xy"], reference_observed=seen), ball)
    values = build_features(np.where(raw["observed"][..., None], raw["xy"], 0.0), ball)
    equal("unrepaired and mask-only pre", mask["pre"], values)
    equal("unrepaired received", raw["features"], values.astype(np.float32))
    states = {
        k: v[..., 0]
        for k, v in dict(
            clean=clean, raw=values, mask=mask["post"], full=full["post"]
        ).items()
    }
    ok = rmfm.available(seen, occupied, ball)
    for value in states.values():
        ok &= np.isfinite(value)
    hit = ok & rmfm.dependencies(seen & ~raw["observed"], occupied)
    out = {}
    for stream in (1, 3):
        for step in (1, 2):
            idx = (stream, slice(2 * step - 2, 2 * step), slice(18))
            scope = {"pair": ok[idx], "hit": hit[idx]}
            stats = {
                k: {
                    q: metrics(v[idx][m], states["clean"][idx][m])
                    for q, m in scope.items()
                }
                for k, v in states.items()
            }
            details = {}
            if step == 1:
                # 保留可比的非命中项，18→19 没有 V、M 读数。
                t, node = np.nonzero(ok[stream, 0, :18])
                loc = (stream, 0, t, node)
                details = dict(
                    index=np.column_stack([t, node]).tolist(),
                    hit=hit[loc].tolist(),
                    errors={
                        k: np.abs(v[loc] - states["clean"][loc]).tolist()
                        for k, v in states.items()
                        if k != "clean"
                    },
                    last_pair=None,
                )
            out[LABELS[stream * 2 + step - 1]] = dict(
                states=ratios(stats),
                indices={k: packed(v) for k, v in scope.items()},
                figure19a=details,
            )
    return out


def totals(rows, assignment):
    counts = np.bincount(assignment, minlength=len(rows)).tolist()

    def weighted(get):
        return [n * get(r) for r, n in zip(rows, counts, strict=True)]

    total = sum(weighted(lambda r: r["pairs"]["total"]))
    groups = {}
    for group in rows[0]["pairs"]["groups"]:
        parts = [r["pairs"]["groups"][group] for r in rows]
        n = sum(m * p["n"] for m, p in zip(counts, parts, strict=True))
        remaining = sum(m * p["unfilled"] for m, p in zip(counts, parts, strict=True))
        groups[group] = dict(n=n, proportion=fraction(n, total), unfilled=remaining)
    motion = {}
    for g in rows[0]["motion"]:
        stages: dict[str, dict] = {}
        for state in rows[0]["motion"][g]["states"]:
            stages[state] = {}
            for which in ("hit", "pair"):
                parts = [r["motion"][g]["states"][state][which] for r in rows]
                n = sum(m * p["n"] for m, p in zip(counts, parts, strict=True))
                sq, err = (
                    fsum(m * p[k] for m, p in zip(counts, parts, strict=True))
                    for k in ("square", "absolute")
                )
                stages[state][which] = ratio(n, sq, err)
        motion[g] = ratios(stages)
    return dict(
        total=total,
        groups=groups,
        boundaries=fraction(groups["enter"]["n"] + groups["leave"]["n"], total),
        motion=motion,
    )


def evaluate(originals, assignment, values, paired, summarize, cfg):
    result = {}
    for c in ("C1", "C2"):
        rounds = []
        for draw in cfg["draws"]:
            raw, mask, full = [
                rc.name(m, c, draw) for m in (rc.RAW, "Mask-Only", rc.FULL)
            ]
            rows = []
            for ref, x, m, f in zip(
                originals, values[raw], values[mask], values[full], strict=True
            ):
                rows.append(
                    dict(
                        pairs=pairs(
                            ref, x, f["fill_coordinates"], f["fill_post_valid"]
                        ),
                        motion=motions(ref, x, m, f),
                    )
                )
            rounds.append(
                dict(
                    draw=draw,
                    **paired(raw, mask),
                    templates=rows,
                    **totals(rows, assignment),
                )
            )
        result[c] = summarize(rounds)
    return result
