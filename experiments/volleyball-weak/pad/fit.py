"""只读 WS-41 训练分数。校准各候选并验证次序统计量，不替用户选档。"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from atsr.pad import get_parameters
from utils.experiment.predict.pad_components import ABLATIONS
from utils.io import need, now, read, save, sha, verify_files
from utils.readers.anatomy import COCO
from ws_trace import ROOT, location, plan, registered, rows, sources, table


def validate(src):
    proof = read(src / "trace.json")
    need(
        proof["schema"] == "atsr.ws41.pad-trace.v1"
        and proof["plan"] == plan()
        and proof["source_sha256"] == sources()
        and not proof["heldout_frames_used"]
        and not proof["labels_used"]
        and proof["checks"] == dict(native_41=2720, package_20=2720),
        "Unverified WS-41 input",
    )
    verify_files(src, proof["indices"])
    pairs, _, old = registered()
    clips, videos = rows(src / "clips.csv"), rows(src / "videos.csv")
    ids = [r["sample_id"] for r in clips]
    need(
        ids == [r["sample_id"] for r in pairs]
        and len(videos) == 31
        and [r["video"] for r in videos for _ in range(int(r["clips"]))]
        == [k.split("-")[0] for k in ids],
        "WS-41 split order mismatch",
    )
    totals = proof["totals"]
    need(
        all(sum(int(r[k]) for r in clips) == n for k, n in totals.items())
        and totals["domain"] == old["centers_h"]
        and totals["observed"] == old["observed"],
        "Training totals changed",
    )
    return videos, totals


def collect(src, videos, totals, method):
    """逐种方案读取。非峰值只在分位数样本中置零，原分数保持不变。"""
    filtered = method != "PeakFilter"
    score_key = method if method in ("MedSub", "ScaleNorm") else "score"
    flag = "peak" if score_key == "score" else method + "_peak"
    n = int(totals["included"])
    samples = np.empty(n, dtype=np.float64)
    joint = np.empty(n, dtype=np.uint8) if method == "PAD" else None
    domain = np.zeros(17, dtype=np.int64)
    count = peaks = zeros = 0
    for v in videos:
        path = src / (v["video"] + ".npz")
        need(
            path.resolve() == path and sha(path) == v["sha256"],
            "Changed trace: " + v["video"],
        )
        with np.load(path, allow_pickle=False) as data:
            can, obs, score = data["can"], data["domain"], data[score_key]
            kept = data[flag] if filtered else can
        need(
            can.shape
            == obs.shape
            == score.shape
            == kept.shape
            == (int(v["clips"]), 37, 12, 17)
            and can.dtype == obs.dtype == kept.dtype == bool
            and score.dtype == np.float64
            and not (kept & ~can).any()
            and not (can & ~obs).any(),
            "Bad training mask",
        )
        domain += obs.sum(axis=(0, 1, 2))
        values = score[can]
        need(np.isfinite(values).all() and (values >= 0).all(), "Undefined score")
        zeros += int((values == 0).sum())
        peaks += int(kept.sum())
        sl = slice(count, count + len(values))
        values[~kept[can]] = 0.0
        samples[sl] = values
        if joint is not None:
            joint[sl] = np.broadcast_to(np.arange(17, dtype=np.uint8), can.shape)[can]
        count += len(values)
    need(
        count == n
        and int(domain.sum()) == totals["domain"]
        and (method != "PAD" or peaks == totals["peaks"]),
        "Different population",
    )
    return (
        samples,
        joint,
        domain,
        dict(
            kept=peaks,
            score_zeros=zeros,
            sample_zeros=n - int(np.count_nonzero(samples)),
        ),
    )


def curves(values, levels, domain):
    """独立对照线性分位数和全排序的相邻值，遇到并列只计严格超过者。"""
    n = len(values)
    need(
        0 < n <= domain
        and values.dtype == np.float64
        and np.isfinite(values).all()
        and (values >= 0).all()
        and list(levels) == sorted(set(levels))
        and all(0 < k < 1000 for k in levels),
        "Empty, invalid or duplicate calibration input",
    )
    q = [1 - k / 1000 for k in levels]
    cuts = np.quantile(values, q, method="linear")
    actual = [int(np.count_nonzero(values > cut)) for cut in cuts]
    values.sort()
    result = []
    for k, level, cut, hits in zip(levels, q, cuts, actual, strict=True):
        rank = (n - 1) * level
        i, j = int(rank), int(np.ceil(rank))
        lo, hi = float(values[i]), float(values[j])
        f = rank - i
        expected = lo + (hi - lo) * f if f < 0.5 else hi - (hi - lo) * (1 - f)
        need(
            expected == cut and hits == n - values.searchsorted(cut, side="right"),
            "Threshold or alarm count mismatch",
        )
        need(
            not result
            or (cut <= result[-1]["threshold"] and hits >= result[-1]["alarms"]),
            "Alarm sets not nested",
        )
        result.append(
            dict(
                alpha=k / 1000,
                threshold=float(cut),
                included=n,
                domain=domain,
                alarms=hits,
                rate=hits / n,
                uar=hits / domain,
                rank=rank,
                lower=lo,
                upper=hi,
            )
        )
    return result


def fit(src, out):
    videos, totals = validate(src)
    cfg = plan()
    base = float(get_parameters("PAD-G").threshold)
    global_rows, components, joint_rows, breakdown = [], [], [], []
    counts = {}
    for method in ("PAD", *ABLATIONS):
        samples, joint, domain, counts[method] = collect(src, videos, totals, method)
        if method == "PAD":
            migrated = int(np.count_nonzero(samples > base))
            for j, name in enumerate(COCO):
                values = samples[joint == j]
                for item in curves(values, cfg["J"], int(domain[j])):
                    joint_rows.append(dict(joint=j, name=name, **item))
            # 对每关节各自排序后汇总全局阈值下的计数，独立复核统一分母。
            global_rows = curves(samples.copy(), cfg["G"], totals["domain"])
            benchmarks = [("FS-G", base, migrated)] + [
                (f"G{k}", r["threshold"], r["alarms"])
                for k, r in zip(cfg["G"], global_rows, strict=True)
            ]
            for j, name in enumerate(COCO):
                values = np.sort(samples[joint == j])
                for arm, t, _ in benchmarks:
                    n = int(len(values) - values.searchsorted(t, side="right"))
                    breakdown.append(
                        dict(
                            arm=arm,
                            threshold=t,
                            joint=j,
                            name=name,
                            domain=int(domain[j]),
                            included=len(values),
                            alarms=n,
                            rate=n / len(values),
                            uar=n / int(domain[j]),
                        )
                    )
            for arm, _, n in benchmarks:
                need(
                    sum(x["alarms"] for x in breakdown if x["arm"] == arm) == n,
                    "Joint tally mismatch",
                )
        else:
            for item in curves(samples, cfg["G"], totals["domain"]):
                components.append(
                    dict(
                        removed=method,
                        unit="pixel" if method == "ScaleNorm" else "torso_length",
                        **item,
                    )
                )
        del samples, joint
    combined = []
    for k in cfg["J"]:
        group = [r for r in joint_rows if r["alpha"] == k / 1000]
        hits = sum(r["alarms"] for r in group)
        need(
            len(group) == 17
            and sum(r["included"] for r in group) == totals["included"],
            "Missing joint",
        )
        combined.append(
            dict(
                alpha=k / 1000,
                included=totals["included"],
                domain=totals["domain"],
                alarms=hits,
                rate=hits / totals["included"],
                uar=hits / totals["domain"],
            )
        )
    for name, records in (
        ("global", global_rows),
        ("joints", joint_rows),
        ("joint_totals", combined),
        ("global_by_joint", breakdown),
        ("components", components),
    ):
        table(out / (name + ".csv"), records)
    save(
        out / "candidates.json",
        dict(
            schema=cfg["schema"],
            window=cfg["window"],
            training_only=True,
            chosen_policy=None,
            chosen_rate=None,
            units="torso_length",
            counts=counts,
            totals=totals,
            fs_transfer=dict(
                threshold=base,
                alarms=migrated,
                rate=migrated / totals["included"],
                uar=migrated / totals["domain"],
            ),
            global_thresholds={
                str(k): r["threshold"]
                for k, r in zip(cfg["G"], global_rows, strict=True)
            },
            joint_thresholds={
                str(k): [r["threshold"] for r in joint_rows if r["alpha"] == k / 1000]
                for k in cfg["J"]
            },
            coco_order=COCO,
        ),
    )
    return {p.name: sha(p) for p in out.iterdir()}


def main(run, check):
    src = location(run)
    out = location(run, "results")
    need(
        out.is_dir() if check else not out.exists(),
        "Use --verify for an existing result",
    )
    identity = dict(
        plan=plan(),
        trace_sha256=sha(src / "trace.json"),
        fit_sha256=sha(__file__),
        anatomy_sha256=sha(ROOT / "utils/readers/anatomy.py"),
        run=run,
        training_only=True,
        formal=False,
        labels_used=False,
        model_training=False,
    )
    with TemporaryDirectory(dir=src) as tmp:
        temp = Path(tmp)
        outputs = fit(src, temp)
        if check:
            receipt = read(out / "receipt.json")
            need(
                {k: receipt[k] for k in identity} == identity
                and receipt["outputs"] == outputs,
                "Replay differs from original",
            )
            verify_files(out, outputs)
        else:
            out.mkdir(parents=True)
            for f in temp.iterdir():
                f.rename(out / f.name)
            save(
                out / "receipt.json",
                dict(
                    **identity,
                    outputs=outputs,
                    time=now(),
                    checks=[
                        "training_roster",
                        "input_hashes",
                        "native_41",
                        "package_20",
                        "sorted_thresholds",
                        "strict_exceedance",
                        "monotone_thresholds",
                        "joint_tallies",
                    ],
                ),
            )
        expected = "".join(
            f"{sha(p)}  {p.name}\n"
            for p in sorted(out.iterdir())
            if p.name != "SHA256SUMS"
        )
        if check:
            need((out / "SHA256SUMS").read_text() == expected, "Result digest mismatch")
        else:
            (out / "SHA256SUMS").write_text(expected)
    print("verified" if check else "created", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    main(args.run, args.verify)
