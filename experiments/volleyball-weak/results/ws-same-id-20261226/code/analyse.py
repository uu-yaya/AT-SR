"""六档同 ID 分位数、关节权重与视频留一。入口仅消费经核对的训练侧缓存。"""

import csv
from pathlib import Path

import numpy as np
from extract import BASE, PIN, TRAIN, WINDOWS, run_path
from utils.experiment.inputs.weight_evidence import LEVELS, thresholds
from utils.experiment.volleyball_weak.stability import by_video, leave_one_out
from utils.experiment.volleyball_weak.statistics import _RECORD, _tails
from utils.experiment.volleyball_weak.verify import rows, verify
from utils.io import need, now, read, save, sha
from utils.readers.anatomy import COCO


def write(path, data):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def wrists(weights):
    return sum(weights[COCO.index(s + "_wrist")] for s in ("left", "right")) * 100


def tvd(a, b):
    return 50 * sum(abs(x - y) for x, y in zip(a, b, strict=True))


def analyse(work, k, output):
    folder = TRAIN / k
    original = read(folder / "summary.json")
    prev = original["tail_quantiles"]
    prior = read(folder / "leave_one_out.json")
    strata = next(d for d in original["identity_diagnostic"] if d["category"] == "same")
    clips = [
        dict(sample_id=r["sample_id"], centers_d=int(r["three_same"]))
        for r in rows(folder / "clip_summary.csv")
    ]
    values = np.memmap(work / (k + ".bin"), mode="r", dtype=_RECORD)
    need(
        len(values) == strata["n"] == sum(r["centers_d"] for r in clips)
        and (values["group"] == 0).all(),
        "Population mismatch",
    )
    d = values["D"].copy()
    limits = thresholds(d)
    need(abs(limits[0] - strata["p99"]) < 1e-10, "Previous same-ID percentile mismatch")
    for old in prev:
        need(
            np.count_nonzero(d > old["threshold_D"]) == old["same"],
            "WS-0 strict exceedance mismatch",
        )
    del d, values
    with (work / (k + ".bin")).open("rb") as f:
        tails, weights = _tails(f, clips, [], limits)
        grouped = by_video(f, _RECORD, clips)
        need(len(grouped) == 31 and f.read(1) == b"", "Missing video or extra records")
    file = output / (k + ".json")
    stability = leave_one_out(grouped, tails, file)
    loo = read(file)
    draws = []
    for cur, old in zip(loo["leave_one_out"], prior["leave_one_out"], strict=True):
        need(
            cur["level"] == old["level"]
            and cur["excluded"] == old["excluded"]
            and cur["invalid"] is None,
            "Unmatched or undefined estimate",
        )
        draws.append(
            dict(
                window=k,
                level=cur["level"],
                excluded=cur["excluded"],
                D=cur["threshold"],
                centers=cur["n"],
                above=cur["total"],
                loo_tvd_pct=cur["tvd"] * 100,
                wrists_same_pct=wrists(cur["weights"]),
                wrists_all_pct=wrists(old["weights"]),
                wrists_change_pp=wrists(cur["weights"]) - wrists(old["weights"]),
            )
        )
    table = []
    detail = []
    for level, a, b, s in zip(LEVELS, prev, tails, stability, strict=True):
        need(
            b["above"] == b["same"] and b["weights"] is not None and s["valid"] == 31,
            "Invalid tail",
        )
        change = [r["wrists_change_pp"] for r in draws if r["level"] == level]
        table.append(
            dict(
                window=k,
                level=level,
                all_n=a["n"],
                same_n=b["n"],
                all_D=a["threshold_D"],
                same_D=b["threshold_D"],
                above=b["above"],
                clips=b["clips"],
                min_count=b["minimum"],
                min_sources=s["minimum_sources"],
                peak_share_pct=100 * s["maximum_share"],
                loo_median_pct=100 * s["median"],
                loo_max_pct=100 * s["maximum"],
                wrists_all_pct=wrists(a["weights"]),
                wrists_same_pct=wrists(b["weights"]),
                wrists_change_pp=wrists(b["weights"]) - wrists(a["weights"]),
                loo_wrists_change_min_pp=min(change),
                loo_wrists_change_max_pp=max(change),
                tvd_same_all_pct=tvd(b["weights"], a["weights"]),
                tvd_same_uniform_pct=tvd(b["weights"], [1 / 17] * 17),
            )
        )
        for j, name in enumerate(COCO):
            detail.append(
                dict(
                    window=k,
                    level=level,
                    joint=j,
                    name=name,
                    centers=b["counts"][j],
                    above=b["exceed"][j],
                    frequency=b["frequencies"][j],
                    weight_all_pct=100 * a["weights"][j],
                    weight_same_pct=100 * b["weights"][j],
                    change_pp=100 * (b["weights"][j] - a["weights"][j]),
                )
            )
        print(
            k,
            level,
            "D",
            round(b["threshold_D"], 6),
            "hits",
            b["above"],
            "wrists",
            round(wrists(b["weights"]), 4),
            flush=True,
        )
    write(output / (k + "-clips.csv"), clips)
    return table, detail, draws


def main(work):
    ext = read(work / "extraction.json")
    need(
        verify(BASE)["receipt_sha256"] == ext["source"] == PIN
        and ext["split"] == "train"
        and ext["extraction"] == sha(Path(__file__).with_name("extract.py"))
        and ext["clips"] == 2720
        and ext["records"] == {k: sha(work / (k + ".bin")) for k in WINDOWS},
        "Stale inputs",
    )
    output = work / "analysis"
    output.mkdir()
    tables = []
    joints = []
    draws = []
    for k in WINDOWS:
        a, b, c = analyse(work, k, output)
        tables.extend(a)
        joints.extend(b)
        draws.extend(c)
    write(output / "summary.csv", tables)
    write(output / "joints.csv", joints)
    write(output / "video_exclusions.csv", draws)
    save(
        output / "receipt.json",
        dict(
            verified_at=now(),
            source=ext,
            code=sha(__file__),
            selected_quantile=None,
            training=False,
            testing=False,
            outputs={p.name: sha(p) for p in sorted(output.iterdir())},
        ),
    )


if __name__ == "__main__":
    main(run_path())
