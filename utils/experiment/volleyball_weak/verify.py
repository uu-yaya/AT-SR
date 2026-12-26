"""核对接入回执、训练名册、各窗口统计分母和逐视频留一记录。"""

import csv

from utils.experiment.inputs.weight_evidence import LEVELS, rates
from utils.io import need, read, sha
from .roster import register
from .study import sources


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_window(folder, train, frames):
    summary = read(folder / "summary.json")
    clips = rows(folder / "clip_summary.csv")
    counts = summary["counts"]
    need(
        [row["sample_id"] for row in clips] == train
        and summary["scope"] == "train"
        and summary["clips"] == len(train)
        and summary["frames_per_clip"] == frames
        and summary["selected_quantile"] is None,
        f"Invalid scope: {folder}",
    )
    for field, n in counts.items():
        need(sum(int(row[field]) for row in clips) == n, f"Incorrect total: {field}")
    need(
        counts["observed"] + counts["native"] == counts["slots_observed"] * frames * 17
        and counts["centers_d"] == sum(s["n"] for s in summary["identity_diagnostic"])
        and counts["changed_id_pairs"] <= counts["reliable_adjacent_pairs"],
        "Bad denominator",
    )
    loo = read(folder / "leave_one_out.json")
    videos = {int(key.split("-")[0]) for key in train}
    expected = {(v, level) for v in videos for level in LEVELS}
    actual = [(r["excluded"], r["level"]) for r in loo["leave_one_out"]]
    need(
        len(actual) == len(expected)
        and set(actual) == expected
        and loo["stability"] == summary["stability"]
        and loo["selected_quantile"] is None,
        "Incomplete leave-one-video-out evidence",
    )
    for level, tail, grouped in zip(
        LEVELS, summary["tail_quantiles"], loo["full"], strict=True
    ):
        n = sum(int(row[level]) for row in clips)
        calc = rates(tail["counts"], tail["exceed"])
        need(
            level == tail["quantile"] == grouped["level"]
            and n == tail["above"] == calc["total"]
            and n == sum(tail[g] for g in ("same", "changed", "unclear"))
            and calc["n"] == counts["centers_d"]
            and calc["weights"] == tail["weights"] == grouped["weights"],
            f"Mismatch: {level}",
        )
    return len(actual)


def verify(base):
    src, train = base / "import", base / "train"
    groups, _ = register(src)
    receipt = read(train / "receipt.json")
    need(
        receipt["scope"] == "training_observations_only"
        and all(
            receipt[k] is False
            for k in ["labels_used", "test_evaluated", "training_started", "frozen"]
        )
        and receipt["selected_quantile"] is None
        and receipt["source_code"] == sources()
        and receipt["source_receipt_sha256"] == sha(src / "archive.json"),
        "Invalid receipt",
    )
    files = {
        str(p.relative_to(train)): sha(p)
        for p in train.rglob("*")
        if p.is_file() and p != train / "receipt.json" and p.resolve() == p
    }
    need(files == receipt["files"], "Training evidence changed")
    keys = groups["train"]
    pairs = rows(train / "pairing.csv")
    need(
        read(train / "split.json") == groups
        and [r["sample_id"] for r in pairs] == keys
        and receipt["paired_clips"] == len(keys)
        and all(
            int(r["first"]) == int(k.split("-")[1]) - 10
            and int(r["last"]) - int(r["first"]) == 19
            for r, k in zip(pairs, keys, strict=True)
        ),
        "Pairing mismatch",
    )
    fs = read(train / "FS-20.json")
    need(
        fs["clips"] == len(keys)
        and fs["centers_d"] == sum(int(r["fs_d"]) for r in pairs),
        "Full-supervision reference mismatch",
    )
    probe = read(train / "probe.json")
    need(
        probe["sample"] == keys[0]
        and probe["verified"]
        and not probe["activity_labels"]
        and not probe["inference"]
        and not probe["official_test"]
        and probe["input_dims"] == 2,
        "Invalid upstream comparison",
    )
    results = {
        name: verify_window(train / name, keys, size)
        for name, size in (("WS-41", 41), ("WS-20", 20), ("WS-20-inner", 20))
    }
    return dict(
        paired=len(keys),
        leave_one_out=results,
        verified=True,
        receipt_sha256=sha(train / "receipt.json"),
    )
