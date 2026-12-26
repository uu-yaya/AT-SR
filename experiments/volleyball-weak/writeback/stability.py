"""事后按视频复算及留一。视频和轮次均不作为相互独立的重复样本。"""

from collections import defaultdict
from statistics import fmean
from ws_sor import paths, ARMS
from ws_trace import rows, table
from utils.io import read, need, sha, verify_files, save


def pool(records):
    """在一个轮次中先合并点级分子与分母。"""

    def total(name):
        return sum(float(r[name]) for r in records)

    targets = total("targets")
    bg = total("unperturbed")
    return dict(
        nme_off=total("after_sum") / targets if targets else None,
        umr=total("modified") / bg,
        background_px_per_1000=sum(
            float(r["unperturbed"]) * float(r["background_px_per_1000"])
            for r in records
        )
        / bg,
    )


def run(out):
    verify_files(out, read(out / "receipt.json")["files"])
    need(read(out / "audit.json")["verified"], "Missing independent audit")
    data = rows(out / "videos.csv")
    actual = {(r["arm"], r["version"]): r for r in rows(out / "rounds.csv")}
    videos = sorted({r["video"] for r in data}, key=int)
    need(
        len(videos) == 8 and len(data) == 8 * 76 and len(actual) == 76, "Invalid videos"
    )
    grouped = defaultdict(list)
    for r in data:
        grouped[r["arm"], r["version"]].append(r)
    for key, group in grouped.items():
        need(sorted((r["video"] for r in group), key=int) == videos, "Unmatched videos")
        for k, x in pool(group).items():
            need(
                (x is None and actual[key][k] == "")
                or (x is not None and abs(x - float(actual[key][k])) < 1e-10),
                "Pooled statistic mismatch",
            )
    report = []
    for scope in ("only", "omit"):
        for vid in videos:
            summary = defaultdict(list)
            for key, group in grouped.items():
                arm, ver = key
                r = actual[key]
                selected = [
                    v for v in group if (v["video"] == vid) == (scope == "only")
                ]
                summary[r["sampling"], r["condition"], arm].append(pool(selected))
            for (s, c, a), group in summary.items():
                need(
                    a in ARMS and len(group) == (1 if c == "C0" else 3), "Bad round set"
                )
                report.append(
                    dict(
                        scope=scope,
                        video=vid,
                        sampling=s,
                        condition=c,
                        arm=a,
                        **{
                            k: fmean(r[k] for r in group)
                            if group[0][k] is not None
                            else None
                            for k in group[0]
                        },
                    )
                )
    table(out / "stability.csv", report)
    save(
        out / "stability.json",
        dict(
            exploratory=True,
            video_count=len(videos),
            source=sha(out / "videos.csv"),
            code=sha(__file__),
            rows=len(report),
            output=sha(out / "stability.csv"),
        ),
    )


if __name__ == "__main__":
    run(paths()[1])
