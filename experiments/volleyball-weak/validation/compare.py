"""验证集探索性取舍。每组分别检查原候选、扩展网格和留一视频，不自动冻结。"""

from collections import defaultdict
from statistics import mean

from ws_validation import paths, verify_protocol, SAMPLING
from ws_trace import rows, table
from utils.io import read, need, verify_files, sha, save
import audit_scores


def ranking(data, excluded, lam):
    # C3、C4 各三轮。未扰动点报警数仅作代价代理，不代表自然姿态错误。
    total = defaultdict(lambda: [0, 0, 0])
    for row in data:
        if row["video"] == excluded:
            continue
        arr = total[row["method"], row["alpha"]]
        arr[0] += int(row["fn"])
        arr[1] += int(row["fp"])
        arr[2] += 1
    return sorted(
        [(sum((fn, lam * fp)), key, fn, fp, n) for key, (fn, fp, n) in total.items()]
    )


def compare(work, out):
    cfg = verify_protocol(work)
    primary = read(out / "scored.json")
    verify_files(out, primary["hashes"])
    extra = out / "sensitivity"
    receipt = read(extra / "receipt.json")
    verify_files(extra, receipt["files"])
    need(
        receipt["verified"]
        and receipt["decision_seal"] == sha(work / "sensitivity/seal.json")
        and primary["seal"] == sha(work / "seal.json"),
        "Score seals changed",
    )
    main_check = audit_scores.audit(work, out)
    if (out / "audit.json").exists():
        need(main_check == read(out / "audit.json"), "Independent scoring mismatch")
    else:
        save(out / "audit.json", main_check)
    core = rows(out / "videos.csv")
    additional = rows(extra / "videos.csv")
    summary = rows(out / "summary.csv") + rows(extra / "summary.csv")
    data = {
        (r["sampling"], r["condition"], r["method"], r["alpha"]): r for r in summary
    }
    videos = sorted({r["video"] for r in core}, key=int)
    need(len(videos) == 8 and len(summary) == len(data) == 41 * 7, "Invalid coverage")
    cuts = {}
    for stage, arms in (
        ("planned", cfg["arms"]),
        ("exploratory", read(extra / "grid.json")["extra"]),
    ):
        for arm in arms:
            key = arm["method"], str(arm["alpha"]) if arm["alpha"] is not None else ""
            cuts[key] = (stage, arm["threshold"] if arm["method"] != "J" else None)
    result = []
    for s in SAMPLING:
        for (method, level), (stage, t) in sorted(
            cuts.items(), key=lambda x: (float(x[0][1] or 0), x[0][0])
        ):
            row = dict(
                sampling=s,
                stage=stage,
                method=method,
                alpha=level,
                global_threshold=t,
                c0_uar=data["clean", "C0", method, level]["uar"],
            )
            for c in ("C3", "C4"):
                for metric in ("rec", "prec", "uar", "rec_sd", "prec_sd", "uar_sd"):
                    row[c.lower() + "_" + metric] = data[s, c, method, level][metric]
            result.append(row)
    by_video = []
    ranks = []
    for mode, raw, n in (("planned", core, 27), ("expanded", core + additional, 41)):
        for s in SAMPLING:
            use = [r for r in raw if r["sampling"] == s]
            need(len(use) == 8 * 6 * n, "Unexpected video count")
            for lam in (0.5, 1.0, 2.0):
                for omit in [None, *videos]:
                    ordered = ranking(use, omit, lam)
                    need(
                        len(ordered) == n
                        and all(
                            o[4] == 6 * (8 - int(omit is not None)) for o in ordered
                        ),
                        "Missing video or draw",
                    )
                    low = ordered[0][0]
                    for loss, (m, a), fn, fp, _ in ordered:
                        # 并列最小的所有方案都保留。
                        if omit is not None and loss > low:
                            break
                        ranks.append(
                            dict(
                                grid=mode,
                                sampling=s,
                                omitted=omit,
                                lambda_fp=lam,
                                method=m,
                                alpha=a,
                                mean_missed=fn / 6,
                                mean_background=fp / 6,
                                cost=loss / 6,
                                minimum=int(loss == low),
                            )
                        )
    allrows = core + additional
    for v in videos:
        sample = [
            r
            for r in allrows
            if r["video"] == v and r["sampling"] in ("clean", "ws_p999")
        ]
        for level in ("0.004", "0.005"):
            for method in ("G", "J"):
                match = [
                    r for r in sample if r["alpha"] == level and r["method"] == method
                ]
                (c0,) = [r for r in match if r["condition"] == "C0"]
                line = dict(
                    video=v, method=method, alpha=level, c0_uar=float(c0["uar"])
                )
                for c in ("C3", "C4"):
                    group = [r for r in match if r["condition"] == c]
                    need(len(group) == 3, "Invalid video draws")
                    for field in ("rec", "prec", "uar"):
                        line[c.lower() + "_" + field] = mean(
                            float(r[field]) for r in group
                        )
                by_video.append(line)
    dest = out / "comparison"
    dest.mkdir()
    for name, records in (
        ("overview", result),
        ("costs", ranks),
        ("by_video", by_video),
    ):
        table(dest / (name + ".csv"), records)
    save(
        dest / "receipt.json",
        dict(
            exploratory=True,
            auto_select=False,
            primary=sha(out / "scored.json"),
            supplementary=sha(extra / "receipt.json"),
            scores_checked=sha(out / "audit.json"),
            code=sha(__file__),
            audit_code=sha(audit_scores.__file__),
            videos=videos,
            files={p.name: sha(p) for p in dest.iterdir()},
        ),
    )
    print("WS-41 validated", len(result), len(ranks), videos)


if __name__ == "__main__":
    compare(*paths())
