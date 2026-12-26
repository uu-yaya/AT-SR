"""仅在全批写回记录封存后评价。逐轮汇集，按轮配对，C0 仅一次。"""

from collections import defaultdict
from statistics import mean, stdev
import shutil
import numpy as np
from utils.io import need, sha, bits, read, save, verify_files, observed, now
from utils.experiment.volleyball_weak.roster import roster
from ws_trace import table, rows
from ws_validation import VERSIONS, SAMPLING
from ws_sor import ARMS, BASE, HERE, paths, setup, public_index, load_public
from score import check_match
import audit_writeback

N = len(VERSIONS)
METRICS = (
    "nme_off",
    "umr",
    "median_px",
    "p95_px",
    "mean_px",
    "modified",
    "modified_clips",
    "alarms",
    "tp",
    "accepted",
    "offset_accepted",
    "beneficial",
    "harmful",
    "no_evidence",
    "no_candidate",
    "unperturbed",
    "targets",
    "background_px_per_1000",
)
PAIRS = ((0, 2), (1, 3), (0, 1), (2, 3))


def measure(xy, truth, scale, alarms, predictions, cfg):
    """全部人工偏移点初值取实测输入误差，仅在接受位置替换相应项。"""
    idx = predictions["idx"].astype(np.int64)
    a, v, t, p, j = idx.T
    need(
        idx.shape == (int(alarms.sum()), 5)
        and ((2 <= t) & (t < 39)).all()
        and alarms[a, v, t - 2, p, j].all()
        and len(np.unique(np.ravel_multi_index((a, v, t - 2, p, j), alarms.shape)))
        == len(a),
        "Alarm keys mismatch",
    )
    on = truth[v, t - 2, p, j]
    accept = predictions["accepted"]
    av = predictions["available"]
    coords = predictions["candidate"]
    gain = predictions["gain"]
    branch = predictions["branch"]
    need(
        np.array_equal(av, branch != 0)
        and np.array_equal(av, np.isfinite(coords).all(1))
        and np.array_equal(av, predictions["source"] != 0)
        and np.array_equal(accept, av & ((branch == 3) | (gain > cfg["threshold"])))
        and np.array_equal((branch == 1) | (branch == 2), np.isfinite(gain)),
        "Candidate or acceptance discrepancy",
    )
    inp = xy[v, t, p, j]
    final = np.where(accept[:, None], coords, inp)
    moved = np.linalg.norm(final - inp, axis=1) > cfg["changed_above_px"]
    change = ~on & moved
    offset = on & accept
    before = (
        np.linalg.norm(inp[offset] - xy[0, t[offset], p[offset], j[offset]], axis=1)
        / scale[p[offset]]
    )
    after = (
        np.linalg.norm(final[offset] - xy[0, t[offset], p[offset], j[offset]], axis=1)
        / scale[p[offset]]
    )
    delta = after - before
    key = a * N + v

    def count(mask, weights=None):
        return np.bincount(key[mask], weights=weights, minlength=4 * N).reshape(4, N)

    versions, tf, slots, joints = np.nonzero(truth)
    distances = np.linalg.norm(
        xy[versions, tf + 2, slots, joints] - xy[0, tf + 2, slots, joints], axis=1
    )
    original = np.bincount(versions, weights=distances / scale[slots], minlength=N)
    targets = np.bincount(versions, minlength=N)
    bg = observed(xy[0]).sum() - targets
    mod = count(change)
    stats = dict(
        targets=np.broadcast_to(targets, (4, N)),
        unperturbed=np.broadcast_to(bg, (4, N)),
        alarms=count(slice(None)),
        tp=count(on),
        accepted=count(accept),
        offset_accepted=count(offset),
        offset_modified=count(on & moved),
        no_candidate=count(~av),
        gate_rejected=count(av & ~accept),
        no_evidence=count(branch == 3),
        fallback=count(predictions["source"] == 4),
        offset_no_candidate=count(on & ~av),
        offset_rejected=count(on & av & ~accept),
        modified=mod,
        modified_clips=(mod > 0).astype(int),
        harmful=count(offset, (delta > 1e-6).astype(float)).astype(int),
        beneficial=count(offset, (delta < -1e-6).astype(float)).astype(int),
        before_sum=np.broadcast_to(original, (4, N)),
        after_sum=original[None] + count(offset, delta),
    )
    need(
        np.array_equal(
            stats["tp"],
            stats["offset_no_candidate"]
            + stats["offset_rejected"]
            + stats["offset_accepted"],
        )
        and (stats["modified"] <= stats["accepted"] - stats["offset_accepted"]).all(),
        "Invalid population partition",
    )
    dist = np.linalg.norm(final[change] - inp[change], axis=1)
    return stats, key[change], dist


def collect(work, cfg):
    seal = read(work / "seal.json")
    need(
        not any(
            seal[k] for k in ("private_read", "labels_used", "ofmr", "training", "test")
        )
        and seal["protocol"] == sha(work / "protocol.json")
        and read(work / "protocol.json") == cfg
        and seal["files"] == sha(work / "sealed.csv")
        and seal["clips"] == 773,
        "Missing or changed seal",
    )
    verify_files(BASE, read(BASE / "inputs.json")["files"])
    meta = rows(BASE / "private.csv")
    need(
        [r["sample_id"] for r in meta] == roster()["validation"],
        "Unexpected validation split",
    )
    pairs = rows(BASE / "pairs.csv")
    lookup = {(r["sample_id"], r["sampling"], int(r["draw"])): r for r in pairs}
    need(len(lookup) == len(pairs) == 9 * len(meta), "Pairing mismatch")
    index = public_index()
    grouped = {}
    for i, (r, item) in enumerate(zip(meta, rows(work / "sealed.csv"), strict=True)):
        sid = r["sample_id"]
        vid = sid.split("-")[0]
        source = BASE / "truth" / f"{i:04d}.npz"
        sealed = work / "sealed" / source.name
        need(
            int(item["index"]) == int(r["index"]) == i
            and sha(source) == r["sha256"]
            and sha(sealed) == item["sha256"],
            "Changed clip",
        )
        xy, flags, *_ = load_public(i, index[i], cfg["grid"])
        need(bits(xy[0]) == r["xy_sha256"], "Mismatch in original coordinates")
        with (
            np.load(source, allow_pickle=False) as data,
            np.load(sealed, allow_pickle=False) as pred,
        ):
            truth = check_match(
                xy,
                data,
                {(s, d): lookup[sid, s, d] for s in SAMPLING for d in (1, 2, 3)},
            )
            stats, key, dist = measure(xy, truth, data["scale"], flags, pred, cfg)
        if vid not in grouped:
            grouped[vid] = ({k: np.zeros_like(val) for k, val in stats.items()}, [], [])
        hist, keys, distances = grouped[vid]
        for k, val in stats.items():
            hist[k] += val
        keys.append(key)
        distances.append(dist)
        if i % 150 == 0 or i == len(meta) - 1:
            print(now(), i + 1, flush=True)
    need(len(grouped) == 8, "Incomplete video coverage")
    return grouped


def build(grouped):
    hist = {
        name: sum(g[0][name] for g in grouped.values())
        for name in next(iter(grouped.values()))[0]
    }
    keys, px = [
        np.concatenate([np.concatenate(g[k]) for g in grouped.values()]) for k in (1, 2)
    ]
    results = []
    for a, arm in enumerate(ARMS):
        for v, (s, c, d) in enumerate(VERSIONS):
            row = dict(arm=arm, version=v, sampling=s, condition=c, draw=d)
            vals = {k: val[a, v].item() for k, val in hist.items()}
            row.update(vals)
            n, u, m = vals["targets"], vals["unperturbed"], vals["modified"]
            lengths = px[keys == a * N + v]
            need(
                len(lengths) == m and u > 0 and (lengths > 1e-6).all(),
                "Bad distance domain",
            )
            med, p95 = (
                np.quantile(lengths, [0.5, 0.95], method="linear")
                if m
                else (None, None)
            )
            row.update(
                nme_input=vals["before_sum"] / n if n else None,
                nme_off=vals["after_sum"] / n if n else None,
                umr=m / u,
                median_px=med,
                p95_px=p95,
                mean_px=float(lengths.mean()) if m else None,
                background_px_per_1000=float(lengths.sum()) * 1000 / u,
            )
            results.append(row)
    return results


def paired(raw):
    index = {(r["arm"], r["version"]): r for r in raw}
    for a, b in PAIRS:
        for i, (s, c, d) in enumerate(VERSIONS):
            x, y = [index[ARMS[k], i] for k in (a, b)]
            need(
                (x["targets"], x["unperturbed"]) == (y["targets"], y["unperturbed"]),
                "Unmatched denominators",
            )
            yield dict(
                arm=ARMS[b] + "-" + ARMS[a],
                version=i,
                sampling=s,
                condition=c,
                draw=d,
                **{
                    k: y[k] - x[k] if x[k] is not None and y[k] is not None else None
                    for k in METRICS
                },
            )


def summarize(raw):
    groups = defaultdict(list)
    for r in raw:
        groups[r["arm"], r["sampling"], r["condition"]].append(r)
    for (arm, s, c), group in groups.items():
        need(
            [r["draw"] for r in group] == ([0] if c == "C0" else [1, 2, 3]),
            "Incomplete round set",
        )
        result = dict(arm=arm, sampling=s, condition=c)
        for k in METRICS:
            x = [r[k] for r in group if r[k] is not None]
            result[k] = mean(x) if x else None
            result[k + "_sd"] = stdev(x) if len(x) > 1 else None
            result[k + "_n"] = len(x)
        yield result


def verify_previous(cfg, raw):
    root = BASE.parent.parent / "results" / BASE.name
    # 原始封存配置中 extra_score 转录漏了 d0。只使用 WS-3 已归档的完整配对回执。
    previous = root / "comparison/receipt.json"
    need(
        sha(previous)
        == "dfc4a20d9ea9afbde7e24af35743bf42888ccbf79205955ceb3fc5bbbf213904",
        "Changed WS-3 comparison receipt",
    )
    reference = read(previous)
    expected_hash = dict(
        planned_score=reference["primary"], extra_score=reference["supplementary"]
    )
    corrected = expected_hash["extra_score"]
    need(
        len(corrected) == 64
        and cfg["planned_score"] == expected_hash["planned_score"]
        and cfg["extra_score"] == corrected[:22] + corrected[24:]
        and corrected[22:24] == "d0",
        "Unexpected difference from the sealed plan",
    )
    expected = {}
    for receipt, k in [
        (root / "scored.json", "planned_score"),
        (root / "sensitivity/receipt.json", "extra_score"),
    ]:
        need(sha(receipt) == expected_hash[k], "Changed PAD scoring receipt")
        p = receipt.parent / "rounds.csv"
        need(
            sha(p)
            == read(receipt).get("hashes", read(receipt).get("files"))["rounds.csv"],
            "Changed PAD table",
        )
        for r in rows(p):
            if r["alpha"] in ("0.004", "0.005"):
                key = (
                    r["method"] + r["alpha"][2:],
                    r["sampling"],
                    r["condition"],
                    int(r["draw"]),
                )
                need(key not in expected, "Duplicate PAD row")
                expected[key] = tuple(int(r[f]) for f in ("alarms", "tp", "targets"))
    need(len(expected) == len(raw) == 76, "Missing upstream scores")
    for r in raw:
        key = (r["arm"], r["sampling"], r["condition"], r["draw"])
        need(
            expected[key] == tuple(r[f] for f in ("alarms", "tp", "targets")),
            "PAD count mismatch",
        )

    return dict(
        original_config=cfg["design"],
        transcription=cfg["extra_score"],
        upstream_sha256=sha(previous),
        full_receipts=expected_hash,
        scope="prior score receipt only, no change to the sealed inputs, decisions or thresholds",
    )


def run(work, out):
    cfg = setup()
    need(not out.exists(), "Use a fresh output directory")
    grouped = collect(work, cfg)
    raw = build(grouped)
    verification = verify_previous(cfg, raw)
    out.mkdir()
    save(out / "scoring_provenance.json", verification)
    pairs = list(paired(raw))
    videos = [dict(video=k, **r) for k, g in grouped.items() for r in build({k: g})]
    for name, data in [
        ("rounds", raw),
        ("summary", list(summarize(raw))),
        ("paired_rounds", pairs),
        ("paired", list(summarize(pairs))),
        ("videos", videos),
    ]:
        table(out / (name + ".csv"), data)
    for name in ("protocol.json", "seal.json"):
        shutil.copyfile(work / name, out / name)
    result = audit_writeback.audit(work, out)
    need(setup() == cfg and result["verified"], "Validation verification failed")
    save(out / "audit.json", result)
    save(
        out / "receipt.json",
        dict(
            time=now(),
            audit=sha(audit_writeback.__file__),
            evaluate=sha(__file__),
            pairing_check=sha(HERE.parent / "validation/score.py"),
            files={p.name: sha(p) for p in out.iterdir() if p.is_file()},
            matched_prior_rows=len(raw),
            auto_select=False,
            formal=False,
        ),
    )
    print(now(), result, flush=True)


if __name__ == "__main__":
    run(*paths())
