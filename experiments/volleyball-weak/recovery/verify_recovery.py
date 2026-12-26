"""Read-only check of WS-6 hashes, missing sources, pairing and group means."""

from math import isclose
from statistics import fmean, stdev

from utils.io import need, read, sha, verify_files
from ws_inputs import WORK, OUT, ROOT, registry
from ws_trace import rows


def match(cell, value):
    need(
        (
            cell == ""
            if value is None
            else isclose(float(cell), value, abs_tol=1e-12, rel_tol=1e-12)
        ),
        "numerical mismatch",
    )


def check_groups(name, metrics):
    data = rows(OUT / (name + "_rounds.csv"))
    summary = rows(OUT / (name + "_summary.csv"))
    groups = (
        ("J_absolute", "J_relative", "V_1", "V_2", "B_vector", "B_angle", "M_1", "M_2")
        if name == "rmfm"
        else ("",)
    )
    members = {}
    for c in [*range(8), 14]:
        for g in groups:
            members[(f"C{c}", g)] = [0] if c == 0 else [1, 2, 3]
    need(
        len(members) == len(summary) and len(data) == 25 * len(groups),
        "incomplete results",
    )
    for line in summary:
        c, g = line["condition"], line.get("group", "")
        vals = [r for r in data if r["condition"] == c and r.get("group", "") == g]
        need(
            [int(r["draw"]) for r in vals] == members.pop((c, g))
            and int(line["draws"]) == len(vals),
            "unexpected draw",
        )
        for m in metrics:
            v = [float(r[m]) for r in vals if r[m] != ""]
            need(len(v) == int(line[m + "_n"]), "undefined draw count")
            match(line[m + "_mean"], fmean(v) if v else None)
            match(line[m + "_sd"], stdev(v) if len(v) > 1 else None)
    return data


def verify():
    config = registry()
    inputs, seal, run = [
        read(OUT / (key + ".json")) for key in ("inputs", "seal", "receipt")
    ]
    verify_files(OUT, run["files"])
    for rec, k in ((inputs, "code"), (seal, "sources"), (run, "sources")):
        verify_files(ROOT, rec[k])
        need(
            not rec["training"]
            and not rec["test"]
            and not rec["labels"]
            and rec["clips"] == 773,
            "scope",
        )
    need(
        inputs["selection"] == config
        and inputs["frames"] == 41
        and run["versions"] == seal["versions"] == 19325
        and run["max_abs_endpoint_replay_px"] < 1e-9
        and seal["inputs"] == sha(OUT / "inputs.json"),
        "configuration",
    )
    for f, r in (("inputs.csv", inputs), ("sealed.csv", seal)):
        need(
            sha(WORK / f) == r["index"]
            and [int(z["index"]) for z in rows(WORK / f)] == list(range(773)),
            "index",
        )
    coord = check_groups(
        "ofmr", ("GFR_pct", "NME_miss_input", "NME_miss", "difference")
    )
    pairs = {}
    for q in coord:
        c, d = q["condition"], int(q["draw"])

        def n(key):
            return int(q[key])

        for source in ("native", "artificial"):
            need(
                n(source) == n(source + "_filled") + n(source + "_remaining"),
                "missing sources",
            )
        need(
            n("clips") == 773
            and n("native_remaining") + n("artificial_remaining")
            == 41 * n("residual_tracks"),
            "tracks",
        )
        if c == "C14":
            need(
                n("pad_skipped") == 773
                and n("artificial") == n("artificial_remaining") > 0
                and not n("sor_accepted"),
                "no endpoint",
            )
        if n("artificial") and c != "C14":
            key = ("Rand" if c in ("C1", "C5", "C7") else "Part", d)
            counts = tuple(
                n(field)
                for field in (
                    "artificial",
                    "artificial_filled",
                    "native_remaining",
                    "evaluable",
                )
            )
            need(counts == pairs.setdefault(key, counts), "pairing")
        match(
            q["GFR_pct"],
            100 * n("artificial_filled") / n("artificial") if n("artificial") else None,
        )
        need(n("evaluable") <= n("artificial_filled"), "score population")
        for k, val in (("NME_miss", "sum_new"), ("NME_miss_input", "sum_old")):
            match(q[k], float(q[val]) / n("evaluable") if n("evaluable") else None)
        match(
            q["difference"],
            float(q["NME_miss"]) - float(q["NME_miss_input"])
            if n("evaluable")
            else None,
        )
    channel = check_groups("rmfm", ("MAE_before", "MAE_after", "delta_MAE"))
    for v in channel:
        k = int(v["eligible"])
        need(
            max(k, int(v["changed"])) <= int(v["dependent"]) <= int(v["defined"]),
            "features",
        )
        for metric, field in [
            ("MAE_before", "sum_abs_pre"),
            ("MAE_after", "sum_abs_post"),
        ]:
            match(v[metric], float(v[field]) / k if k else None)
        match(
            v["delta_MAE"],
            float(v["MAE_after"]) - float(v["MAE_before"]) if k else None,
        )
    print("Verified WS-6: 773 clips, 25 versions per clip, 25 OFMR and 200 RMFM rows.")


if __name__ == "__main__":
    verify()
