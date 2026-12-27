"""在选档之后检查验证集视频构成的影响。不会重新选档或更改锁。"""

from collections import Counter, defaultdict
import csv
from .grid_entry import PLAN, scope, publish
from .grid_select import CS, FULL, DEST, VERSIONS, csvout, locked, winner
from .grid_review import contrasts
from utils.io import need, read, sha


def validation_data(bp):
    root, _, _ = scope(bp)
    locked(root)
    cells = defaultdict(list)
    with (root / "validation/clips.csv").open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            if r["method"] == FULL:
                cells[r["version"]].append(r)
    need(set(cells) == set(VERSIONS), "Incomplete validation matrix")
    videos = defaultdict(Counter)
    rows = cells["C0"]
    for r in rows:
        z = videos[int(r["video"])]
        z["c0_correct"] += int(r["correct"])
        z["changed"] += int(r["c0_changed"])
        z["observed"] += int(r["c0_observed"])
    pack = dict(
        keys=[[int(r["video"]), int(r["anchor"])] for r in rows],
        labels=[int(r["label"]) for r in rows],
        pred={},
    )
    for c in CS:
        for draw in (1, 2, 3):
            chunk = cells[f"{c}-{draw}"]
            need(
                [[int(r["video"]), int(r["anchor"])] for r in chunk] == pack["keys"]
                and [int(r["label"]) for r in chunk] == pack["labels"],
                "Validation mismatch",
            )
            pack["pred"][f"AT-SR:{c}:{draw}"] = [int(r["prediction"]) for r in chunk]
            for r in chunk:
                z = videos[int(r["video"])]
                z["correct"] += int(r["correct"])
                z["n"] += 1
    return videos, pack


def run():
    choice = read(DEST / "selection.json")
    base, chosen = PLAN["reference_bp"], choice["selected_bp"]
    raw = {k: validation_data(k) for k in PLAN["levels_bp"]}
    videos = sorted(raw[base][0])
    checks = []
    for v in videos:
        stats = {}
        for k, (t, _) in raw.items():
            s = sum((t[u] for u in videos if u != v), Counter())
            stats[k] = {
                j: s[j] for j in ("correct", "n", "c0_correct", "changed", "observed")
            }
            stats[k]["bp"] = k
        wins = winner(stats.values())
        checks.append(
            dict(
                omitted_video=v,
                kept_judgments=stats[base]["n"],
                best_bp="|".join(map(str, wins)),
                retained=int(chosen in wins),
                selected_vs_reference_pp=100
                * (stats[chosen]["correct"] - stats[base]["correct"])
                / stats[base]["n"],
            )
        )
    dif = contrasts(raw[chosen][1], raw[base][1])
    publish(
        DEST / "validation_sensitivity.json",
        dict(
            selection=sha(DEST / "selection.json"),
            retained=sum(r["retained"] for r in checks),
            total=len(videos),
            by_video=csvout("validation_loo", checks),
            paired=csvout("validation_paired", dif),
        ),
    )
    print("Post-selection descriptive check", dif[-1], checks)


if __name__ == "__main__":
    run()
