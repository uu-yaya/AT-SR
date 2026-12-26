"""Check whether the no-evidence effect depends on the structural cutoff."""

from statistics import mean, stdev
from ws_trace import rows, table
from utils.io import need, save, read, sha, now
from branch import ANCHOR, OUT


def counts(r, k):
    return sum(int(x[k]) for x in r)


def run():
    audit = read(OUT / "audit.json")
    need(
        audit["verified"] and sha(OUT / "rounds.csv") == audit["sha256"]["rounds.csv"],
        "audit",
    )
    full = rows(OUT / "rounds.csv")
    arms = [a for a in rows(OUT / "ranking.csv") if a["policy"] != "G0"]
    data = {
        (r["policy"], r["threshold"], r["condition"], int(r["draw"])): r for r in full
    }
    anchor = str(ANCHOR)
    matched = []
    for c in range(8):
        label = "C" + str(c)
        draws = [0] if c == 0 else [1, 2, 3]
        direct = [data["F1", anchor, label, d] for d in draws]
        retain = [data["F2", anchor, label, d] for d in draws]
        diffs = {k: [] for k in ("nme_off", "umr", "bg_px_per_1000")}
        for a, b in zip(direct, retain, strict=True):
            for k, v in diffs.items():
                if a[k]:
                    v.append(float(b[k]) - float(a[k]))
        gap = {
            k: counts(direct, k) - counts(retain, k)
            for k in ("beneficial", "harmful", "modified", "accepted_off")
        }
        need(
            gap["accepted_off"] == counts(direct, "no_evidence_off")
            and gap["harmful"] == counts(direct, "harmful_noev")
            and gap["modified"] == counts(direct, "modified_noev"),
            "isolated branch",
        )
        for cfg in arms:
            if cfg["policy"] != "F1":
                continue
            for a, b, d in zip(direct, retain, draws, strict=True):
                u, v = [
                    data[policy, cfg["threshold"], label, d] for policy in ("F1", "F2")
                ]
                for k in (*gap, "after_sum", "bg_move_px"):
                    need(
                        abs((float(a[k]) - float(b[k])) - (float(u[k]) - float(v[k])))
                        < 1e-7,
                        "threshold interaction",
                    )
        r = dict(
            condition=label,
            draws=len(draws),
            targets=counts(direct, "targets"),
            rejected_clips=counts(direct, "rejected_clips"),
            rejected_targets=counts(direct, "rejected_targets"),
            **gap,
        )
        for k, v in diffs.items():
            r["F2_minus_F1_" + k] = mean(v) if v else None
            r["sd_" + k] = stdev(v) if len(v) > 1 else None
        matched.append(r)
    table(OUT / "no_evidence.csv", matched)
    loo = rows(OUT / "leave_video_out.csv")
    robustness = []
    for arm in arms:
        q = [r for r in loo if r["arm"] == arm["arm"]]
        need(len(q) == 8, "video coverage")
        robustness.append(
            {
                **arm,
                "pass_count": counts(q, "pass_both"),
                "rank1_count": sum(t["rank"] == "1" for t in q),
                "omitted_failures": "|".join(
                    r["excluded_video"] for r in q if r["pass_both"] == "0"
                ),
            }
        )
    table(OUT / "sensitivity.csv", robustness)
    save(
        OUT / "diagnostic.json",
        dict(
            time=now(),
            audit=sha(OUT / "audit.json"),
            code=sha(__file__),
            unchanged_paired_effect_across_cuts=len(arms) // 2,
            version_totals={
                k: counts(matched, k)
                for k in (
                    "targets",
                    "rejected_clips",
                    "rejected_targets",
                    "accepted_off",
                    "modified",
                    "beneficial",
                    "harmful",
                )
            },
            reference="F1 counts minus F2 counts; F2 minus F1 for rates and errors",
            policy_changed=False,
        ),
    )


if __name__ == "__main__":
    run()
