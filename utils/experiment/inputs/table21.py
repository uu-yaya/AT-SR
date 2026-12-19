"""从逐片段原始观测重建表 21。人体和球独立判定，保留分母和成员。"""

from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from utils.io import sha
from utils.readers import anatomy
from . import population
from .population import detail_arrays, offset_plan


def fraction(n, d):
    return n / d if d else None


def quantiles(values, levels):
    if not len(values):
        return [None] * len(levels)
    return np.percentile(values, levels, method="linear").tolist()


def counts(values, total):
    return [
        int((values == total).sum()),
        int(((values > 0) & (values < total)).sum()),
        int((values == 0).sum()),
    ]


def store_detail(folder, artifacts, record, xy, valid, names):
    arrays = detail_arrays(xy, valid, names)
    validate_members(record, arrays, valid)
    with NamedTemporaryFile(dir=folder) as tmp:
        np.savez_compressed(tmp, **arrays)
        tmp.flush()
        digest = sha(tmp.name)
        dest = folder / (digest + ".npz")
        if dest.exists():
            if sha(dest) != digest:
                raise ValueError(f"{record['sample']}: damaged center detail {dest}")
        else:
            try:
                dest.hardlink_to(tmp.name)
            except FileExistsError:
                if sha(dest) != digest:
                    raise ValueError(f"Conflicting detail {dest}")
    p = dict(
        detail=str(dest.relative_to(artifacts)),
        sha256=digest,
        scale_px=[float(v) if v > 0 else None for v in arrays["scale"]],
        scale_frames=arrays["measured"].sum(0).tolist(),
        bins=arrays["bins"].tolist(),
        H=arrays["H"].sum((0, 2)).tolist(),
        T=arrays["T"].sum((0, 2)).tolist(),
        **offset_plan(arrays["H"], arrays["E"]),
    )
    if record["split"] == "train":
        p["training_centers"] = int(arrays["estimate"].sum())
    if arrays["estimate"].any():
        t, m, j = map(
            int,
            np.unravel_index(
                np.where(arrays["estimate"], arrays["D"], -1).argmax(), valid.shape
            ),
        )
        p["max_deviation"] = dict(
            sample=record["sample"],
            slot=m,
            joint=j,
            t=t,
            frame=record["frames"][t],
            D=float(arrays["D"][t, m, j]),
            xy=xy[t - 1 : t + 2, m, j].tolist(),
            scale_px=p["scale_px"][m],
        )
    record["population"] = p
    return arrays


def motion_stats(values, mask, total):
    result = []
    for j in range(mask.shape[-1]):
        x = values[..., j][mask[..., j]]
        median, p95, p99 = quantiles(x, [50, 95, 99])
        result.append(
            dict(valid=len(x), excluded=total - len(x), median=median, p95=p95, p99=p99)
        )
    return result


def human_summary(rows, details):
    arrays = [details[r["sample"]] for r in rows]
    scales = np.concatenate([a["scale"] for a in arrays])
    bins = np.concatenate([a["bins"] for a in arrays])
    slots = np.array([r["slots"] for r in rows])
    tracks = np.concatenate([a["observed"].sum(0) for a in arrays])[bins >= 0]
    n = (slots > 0).sum(1)
    S, M = len(rows), int(n.sum())
    freq = np.bincount(n, minlength=slots.shape[1] + 1)
    pairs = np.concatenate([a["pairs"] for a in arrays], axis=1)
    px = np.concatenate([a["px"] for a in arrays], axis=1)
    nframes = pairs.shape[0] + 1
    joints = tracks.shape[1]
    good = pairs & (scales[None, :, None] > 0)
    measured_px = np.divide(
        px, scales[None, :, None], out=np.zeros_like(px), where=good
    )
    valid_scales = scales[scales > 0]
    low, p1, median, p99, high = quantiles(valid_scales, [0, 1, 50, 99, 100])
    motion = {
        key: motion_stats(x, mask, (nframes - 1) * M)
        for key, x, mask in [
            ("pixels", px, pairs),
            ("scaled_px", px, good),
            ("normalized", measured_px, good),
        ]
    }
    observations, native, invalid = (
        sum(r[k] for r in rows) for k in ("observed", "native", "F")
    )
    groups = []
    for k in range(3):
        h, t = (
            sum(int(a[key][:, a["bins"] == k].sum()) for a in arrays)
            for key in ("H", "T")
        )
        groups.append([int((bins == k).sum()), h, t])
    plans = Counter(r["population"]["zero_reason"] or "positive" for r in rows)
    joint_missing = M * nframes - tracks.sum(0)
    extremes = [
        p["max_deviation"] for r in rows if "max_deviation" in (p := r["population"])
    ]
    summary = dict(
        S=S,
        M=M,
        O=observations,
        A=native,
        F=invalid,
        slots=counts(slots, nframes * joints)[::-1],
        occupancy=freq.tolist(),
        incomplete=S - int(freq[-1]),
        empty_slot_rate=fraction(
            int(freq @ np.arange(slots.shape[1], -1, -1)), slots.size
        ),
        trajectories=counts(tracks, nframes),
        trajectory_frames=int(tracks.sum()),
        native_rate=fraction(native, nframes * joints * M),
        joint_missing=joint_missing.tolist(),
        joint_missing_rate=[fraction(int(x), M * nframes) for x in joint_missing],
        scale=dict(
            valid=len(valid_scales),
            unavailable_rate=fraction(M - len(valid_scales), M),
            minimum=low,
            p1=p1,
            median=median,
            p99=p99,
            maximum=high,
        ),
        pairs=[
            int(pairs.sum()),
            int((nframes - 1) * joints * M - pairs.sum()),
            int(good.sum()),
        ],
        motion=motion,
        bins=groups,
        excluded_centers=groups[0][1] + groups[1][1],
        estimate=groups[1][2] + groups[2][2],
        max_deviation=max(extremes, key=lambda d: d["D"], default=None),
        e=groups[2][1],
        N=sum(r["population"]["N"] for r in rows),
        plan_clips={
            k: plans[k]
            for k in ("no_observed_center", "scale_excluded", "below_half", "positive")
        },
    )

    checks = [
        sum(summary["slots"]) == slots.size,
        sum(summary["slots"][1:]) == M,
        int(freq.sum()) == S and int(freq @ np.arange(len(freq))) == M,
        observations + native + invalid == nframes * joints * M,
        sum(summary["trajectories"]) == joints * M
        and int(tracks.sum()) == observations,
        sum(summary["pairs"][:2]) == (nframes - 1) * joints * M,
        sum(x[0] for x in groups) == M
        and all(0 <= t <= h <= (nframes - 4) * joints * m for m, h, t in groups),
        summary["e"] == sum(r["population"]["e"] for r in rows),
        sum(summary["plan_clips"].values()) == S,
    ]
    if not all(checks):
        raise ValueError(f"Table 21 inconsistent near {rows[0]['sample']}: {checks}")
    return summary


def validate_members(record, arrays, valid):
    center = valid.copy()
    center[[0, 1, -2, -1]] = False
    triplet = center & np.roll(valid, 1, axis=0) & np.roll(valid, -1, axis=0)
    scale = arrays["scale"][None, :, None]
    for key, expected in [
        ("H", center),
        ("T", triplet),
        ("estimate", triplet & (scale > 0)),
        ("E", center & (scale >= 5)),
        ("intersection", triplet & (scale >= 5)),
    ]:
        actual = (
            arrays["E"] & arrays["estimate"] if key == "intersection" else arrays[key]
        )
        if not np.array_equal(actual, expected):
            point = np.argwhere(actual != expected)[0].tolist()
            raise ValueError(f"{record['sample']} {key} mismatch at {point}")


def ball_summary(rows):
    available = np.array([len(r["ball"]) - len(r["missing_ball"]) for r in rows])
    total = sum(len(r["ball"]) for r in rows)
    missing = total - int(available.sum())
    if total != len(rows) * 20 or any(
        np.shape(r["ball"]) != (20, 2)
        or np.flatnonzero(~np.any(r["ball"], axis=1)).tolist() != r["missing_ball"]
        for r in rows
    ):
        raise ValueError("Inconsistent ball coverage")
    return dict(
        clips=counts(available, 20),
        positions=total,
        observed=int(available.sum()),
        missing=missing,
        missing_rate=fraction(missing, total),
    )


def routing_checks(result, split, rows, *, by_video=False):
    """按来源去重，只有登记片段本身出错才计为失败片段。"""
    issues = result["issues"][split]
    status = result["status"][split]
    extras = {} if by_video else result["unassigned"]
    local_videos = {str(r["video"]) for r in rows}
    if by_video:
        status = dict.fromkeys(status, True)
    source_ids: dict[str, set] = {}
    failed: dict[str, set] = {}
    for role in ("human", "ball", "labels"):
        affected = {
            name
            for key in (role, role + "_registry")
            for values in issues.get(key, {}).values()
            for name in values
            if not by_video or name.split("-")[0] in local_videos
        }
        if role == "labels":
            videos = set(map(str, issues.get("label_sources", [])))
            videos.update(str(v) for v, _ in issues.get("label_rows", []))
            videos.update(name.split("-")[0] for name in affected)
            source_ids[role] = videos & local_videos if by_video else videos
            failed[role] = {
                r["sample"]
                for r in rows
                if r["sample"] in affected
                or str(r["video"]) in set(map(str, issues.get("label_sources", [])))
            }
        else:
            failed[role] = {
                r["sample"]
                for r in rows
                if not r["ready"][role] or r["sample"] in affected
            }
            source_ids[role] = affected | {
                r["sample"] for r in rows if r["sources"][role]["status"] != "read"
            }
        source_ids[role].update(extras.get(role, []))
        if source_ids[role] or failed[role]:
            status.update({role: False, "paired": False})
    failed["paired"] = set.union(*failed.values())
    source_ids["paired"] = {
        (role, k) for role, items in source_ids.items() for k in items
    }
    checks = {
        role: dict(
            state="passed" if status[role] else "incomplete",
            failed_clips=len(failed[role]),
            failed_sources=len(source_ids[role]),
        )
        for role in failed
    }
    checks["unassigned"] = dict(
        state="incomplete" if extras else "passed",
        failed_sources=sum(map(len, extras.values())),
        failed_clips=0,
    )
    return checks


def summarize(source, result, shared, artifacts):
    folder = shared / "details"
    folder.mkdir(parents=True, exist_ok=True)
    result["statistics_code"] = {
        p.name: sha(p)
        for p in (Path(__file__), Path(population.__file__), Path(anatomy.__file__))
    }
    table = result["table21"] = {
        k: {"state": "not_run"} for k in ("train", "validation", "test")
    }
    for split, status in result["status"].items():
        rows = [r for r in result["records"] if r["split"] == split]
        details = {}
        for r in rows:
            if r["ready"]["human"]:
                try:
                    _, xy, valid, names = source.human_record(r)
                    details[r["sample"]] = store_detail(
                        folder, artifacts, r, xy, valid, names
                    )
                except (ValueError, OSError) as exc:
                    r["errors"]["population"] = [str(exc)]
                    r["ready"].update(human=False, paired=False)
                    status.update(human=False, paired=False)
                    result["ok"] = False

        def group(batch, *, by_video=False):
            checks = routing_checks(result, split, batch, by_video=by_video)
            return dict(
                state=checks["paired"]["state"],
                checks=checks,
                human=human_summary(batch, details)
                if checks["human"]["state"] == "passed"
                else None,
                ball=ball_summary(batch)
                if checks["ball"]["state"] == "passed"
                else None,
            )

        summary = table[split] = group(rows)
        summary["videos"] = {
            str(v): group([r for r in rows if r["video"] == v], by_video=True)
            for v in sorted({r["video"] for r in rows})
        }
