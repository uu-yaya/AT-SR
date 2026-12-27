"""封存后核对 99 个版本的逐片段类别，并按视频配对比较选档与预设档。"""

import csv
from pathlib import Path
import shutil
import sys
import numpy as np
from utils.io import need, sha, read, now
from .grid_entry import PLAN, WORK, scope, publish
from .grid_select import CS, DEST, locked, csvout
from .grid_test import _parent
from .pad_contract import checked_json
from .inputs.build import fingerprint


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def diagnostics(out, bp, tau):
    """只在封存后，从本档 PAD 逐片段验真和实验 2.3B 全偏移点评价复核。"""
    from collections import Counter
    from . import formal_pad as pad, formal_pad_review as review
    from .grid_entry import setup

    setup(tau, bp / 10000)
    pad.CAL = read(out / "pad/calibration-pin.json")["sha256"]
    e = read(out / "pad/test-seal.json")
    need(e["calibration"] == pad.CAL, "Diagnostic calibration")
    folder = out / "sor/reports/test"
    report = read(folder / "receipt.json")
    need(report["tables_sha256"] == sha(folder / "tables.json"), "SOR receipt")
    results = []
    for c in CS:
        for d in (1, 2, 3):
            name = f"{c}-{d}"
            stats = Counter()
            for _, rec, truth in review.linked(out / "pad", e, c, d):
                z = rec["B"]
                rates = review.metrics(z, truth, {"PAD-G": z["alarm"]})["PAD-G"]
                stats.update(
                    dict(
                        n=1,
                        tp=rates["rec"]["numerator"],
                        offsets=rates["rec"]["denominator"],
                        alarms=rates["prec"]["denominator"],
                        untouched=rates["uar"]["denominator"],
                        untouched_alarms=rates["uar"]["numerator"],
                    )
                )
            b = checked_json(
                folder / (name + ".json"), report["files"][name]["summary"]
            )["2.3B"]
            n, tp, k = stats["offsets"], stats["tp"], stats["alarms"]
            need(
                stats["n"] == 1337
                and n == b["offsets"]
                and k == tp + stats["untouched_alarms"]
                and n > 0
                and abs(b["full"]["nmeoff"] - b["full"]["error_sum"] / n) < 1e-12,
                name,
            )
            results.append(
                dict(
                    bp=bp,
                    version=name,
                    **stats,
                    recall=tp / n,
                    precision=tp / k if k else None,
                    f1=2 * tp / (n + k),
                    uar=stats["untouched_alarms"] / stats["untouched"],
                    nme_off=b["full"]["nmeoff"],
                )
            )
    publish(
        out / "diagnostics.json",
        dict(arm=bp, tau=tau, values=results, source=sha(folder / "receipt.json")),
    )


def check(x, bp):
    out, _, tau = scope(bp)
    lock = locked(out)
    tail = _parent(out, "done", lock)
    reg = read(WORK / "registration.json")
    pin = read(out / "汇总/清单.json")
    need(
        len(pin["files"]) == 11
        and all(sha(out / "汇总" / p) == h for p, h in pin["files"].items()),
        "Score export",
    )
    report = checked_json(out / "recognition/tables.json", pin["sources"]["tables"])
    bind = checked_json(out / "recognition/binding.json", report["binding"])
    net = checked_json(out / "network-output/final.json", report["approval"])
    index = read(out / "network-input/index.json")
    labels = np.asarray(bind["labels"])
    need(
        net["origin"]["model_sha256"] == reg["model"]
        and net["origin"]["input_index"] == sha(out / "network-input/index.json")
        and len(index["pins"]) == 28
        and len(net["pins"]) == 99
        and set(index["allocation"]["all"]) == set(net["pins"]) == set(bind["pred"])
        and len(labels) == len(set(map(tuple, bind["keys"]))) == 1337
        and len(set(k[0] for k in bind["keys"])) == 16,
        "Recognition matrix or identity",
    )
    check0 = checked_json(
        x / "recognition/tables.json",
        "6501ee18b26b9ce3081aeda4288ee954b376d1b2d9efe16ffb1cc94c225b1fcb",
    )
    old = checked_json(x / "recognition/binding.json", check0["binding"])
    need(
        all(old[k] == bind[k] for k in ("labels", "keys", "classes")),
        "Wrong reference roster",
    )
    table = {r["输入版本"]: r for r in rows(out / "汇总/02_全部识别版本.csv")}
    for name, h in net["pins"].items():
        piece = checked_json(out / "network-output" / (fingerprint(name) + ".json"), h)
        pred = np.asarray([q["scores"] for q in piece["rows"]])
        need(
            pred.shape == (1337, 8)
            and np.isfinite(pred).all()
            and pred.argmax(1).tolist() == bind["pred"][name]
            and int((pred.argmax(1) == labels).sum()) == int(table[name]["判对"]),
            name,
        )
        method = index["allocation"]["all"][name][0]
        if bp == 50 or method in ("Clean-Ref", "Unrepaired", "Mask-Only", "Miss-Only"):
            need(old["pred"][name] == bind["pred"][name], f"Control drift {name}")
    need(
        len(read(out / "pad/test-seal.json")["versions"]) == 43
        and read(out / "recover/ready.json")["records"] == 25403
        and len(read(out / "sor/test.index.json")["pins"]) == 25
        and read(out / "local-metrics/index.json")["inputs"] == 132363,
        "Local matrix",
    )
    result = DEST / out.name
    result.mkdir(parents=True, exist_ok=True)
    if not (out / "cleanup.json").exists():
        diagnostics(out, bp, tau)
    copies = [
        out / "diagnostics.json",
        out / "sor/reports/test/receipt.json",
        out / "pad/calibration.json",
        out / "validation/summary.json",
        out / "pad/grid-review.json",
        out / "analysis-freeze.json",
        out / "sor/reports/test/tables.json",
        out / "recover/tables/report.json",
        out / "local-metrics/receipt.json",
        out / "network-output/final.json",
        out / "recognition/tables.json",
    ]
    copies += [
        f
        for p in ("汇总", "recover/tables", "local-metrics/tables", "stages")
        for f in (out / p).glob("*")
        if f.suffix in (".csv", ".json")
    ]
    copies += [
        out / f"pad/evaluation/test/{item}/report.json" for item in ("D1", "D23", "D4")
    ]
    for f in copies:
        p = result / f.relative_to(out)
        p.parent.mkdir(exist_ok=True, parents=True)
        if not p.exists():
            shutil.copyfile(f, p)
        need(sha(f) == sha(p), "Result changed")
    # 带标签的逐片段数组只留在本地工作目录。
    receipt = dict(
        bp=bp,
        tau=tau,
        selection=lock,
        final_stage=tail,
        model=reg["model"],
        input_versions=43,
        recognition_versions=99,
        predictions=132363,
        binding=report["binding"],
        verified_files={str(f.relative_to(out)): sha(f) for f in copies},
    )
    print(now(), "verified", bp, publish(result / "review.json", receipt), flush=True)


def compact(bp):
    """仅回收本次单档已复核、可从固定输入再生的大型临时数组，保留所有封存预测与评分。"""
    out, _, _ = scope(bp)
    review = read(DEST / out.name / "review.json")
    need(
        review["selection"] == locked(out)
        and review["final_stage"] == _parent(out, "done", locked(out))
        and all(
            sha(DEST / out.name / k) == h for k, h in review["verified_files"].items()
        ),
        "Not archived",
    )
    need(
        out.resolve() == out and out.parent == WORK and out.name == f"bp{bp:03d}",
        "Unsafe output root",
    )
    disposable = [
        "pad/validation",
        "pad/test",
        "sor/runs",
        "sor/adjacent",
        "recover/sealed",
        "recover/features",
        "local-metrics/rounds",
        "pairs",
        "t4",
        "train-input",
    ]
    raw = list((out / "network-input").glob("*/*.raw"))
    if not (out / "cleanup.json").exists():
        need(len(raw) == 99, "Unverified raw input count")
        publish(
            out / "cleanup.json",
            dict(
                review=sha(DEST / out.name / "review.json"),
                raw={str(f.relative_to(out)): sha(f) for f in raw},
                regenerated=disposable,
            ),
        )
    temporary = read(out / "cleanup.json")
    need(
        temporary["review"] == sha(DEST / out.name / "review.json")
        and temporary["regenerated"] == disposable
        and len(temporary["raw"]) == 99,
        "Mismatch after archive",
    )
    for f in raw:
        need(
            f.resolve() == f
            and temporary["raw"].get(str(f.relative_to(out))) == sha(f),
            "Unexpected raw location",
        )
        f.unlink()
    for name in temporary["regenerated"]:
        p = out / name
        need(
            p.resolve() == p
            and p.is_relative_to(out)
            and ".." not in p.parts
            and p != out,
            "Unexpected path",
        )
        if p.is_dir():
            shutil.rmtree(p)
    print(now(), "retained seals, predictions, metrics and review", bp, flush=True)


def contrasts(r, ref):
    need(r["keys"] == ref["keys"] and r["labels"] == ref["labels"], "Mismatch")
    y = np.asarray(r["labels"])
    videos = np.asarray([p[0] for p in r["keys"]])
    counts = np.array([(videos == v).sum() for v in np.unique(videos)])
    rng = np.random.Generator(np.random.PCG64(PLAN["fixed"]["bootstrap_video_seed"]))
    ix = rng.integers(0, len(counts), size=(10000, len(counts)))

    def hits(d):
        return np.array(
            [
                [np.asarray(d["pred"][f"AT-SR:{c}:{i}"]) == y for i in [1, 2, 3]]
                for c in CS
            ]
        )

    b, a = hits(r), hits(ref)
    dif = b.astype(int) - a.astype(int)
    byvideo = np.stack(
        [dif[:, :, videos == v].sum(axis=2) for v in np.unique(videos)], axis=2
    )
    out = []
    for j, c in enumerate(CS + ["C3-C7"]):
        sl = slice(j, j + 1) if j < len(CS) else slice(None)
        total = byvideo[sl].sum(axis=(0, 1))
        cell_count = dif[sl].shape[0] * 3
        dist = 100 * total[ix].sum(axis=1) / (cell_count * counts[ix].sum(axis=1))
        lo, hi = np.quantile(dist, [0.025, 0.975], method="linear")
        out.append(
            dict(
                condition=c,
                base_pct=100 * a[sl].mean(),
                selected_pct=100 * b[sl].mean(),
                delta_pp=100 * dif[sl].mean(),
                low_pp=lo,
                high_pp=hi,
                PF=int((dif[sl] > 0).sum()),
                NF=int((dif[sl] < 0).sum()),
                n=dif[sl].size,
            )
        )
    return out


def summary():
    choice = read(DEST / "selection.json")
    import statistics

    rows_test = []
    detail = []
    seals = {}
    for bp in PLAN["levels_bp"]:
        out, _, tau = scope(bp)
        root = DEST / out.name
        rec = read(root / "review.json")
        need(
            rec["selection"] == locked(out)
            and all(sha(root / k) == h for k, h in rec["verified_files"].items()),
            "Review",
        )
        seals[out.name] = sha(root / "review.json")
        m = rows(root / "汇总/03_整体对比.csv")
        by = {c: sum(int(z["修复判对"]) for z in m if z["条件"] == c) for c in CS}
        need(
            len(m) == 25 and all(sum(z["条件"] == c for z in m) == 3 for c in CS),
            "Recognition draws",
        )
        u = next(
            z
            for z in rows(root / "local-metrics/tables/unperturbed.csv")
            if z["method"] == "AT-SR"
        )
        z0 = next(z for z in m if z["条件"] == "C0")
        diag = read(root / "diagnostics.json")["values"]
        need(len(diag) == 15 and all(t["bp"] == bp for t in diag), "Diagnostics")
        detail.extend(diag)
        rows_test.append(
            dict(
                bp=bp,
                alpha_pct=bp / 100,
                tau=tau,
                selected=bp in choice["tied_bp"],
                **{
                    k: statistics.mean(t[k] for t in diag if t[k] is not None)
                    for k in ("recall", "precision", "f1", "uar", "nme_off")
                },
                correct=sum(by.values()),
                n=15 * 1337,
                mca_pct=100 * sum(by.values()) / (15 * 1337),
                c0_mca_pct=float(z0["修复MCA_pct"]),
                umr_pct=100 * float(u["umr"]),
                **{c + "_pct": 100 * h / (3 * 1337) for c, h in by.items()},
            )
        )

    def data(k):
        p = scope(k)[0]
        return checked_json(
            p / "recognition/binding.json",
            read(DEST / p.name / "review.json")["binding"],
        )

    paired = contrasts(data(choice["selected_bp"]), data(PLAN["reference_bp"]))
    print("Selected vs baseline:", paired[-1])
    publish(
        DEST / "final.json",
        dict(
            selection=sha(DEST / "selection.json"),
            reviews=seals,
            test=csvout("test", rows_test),
            rounds=csvout("test_diagnostics", detail),
            contrast=csvout("paired", paired),
            check=sha(__file__),
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        summary()
    else:
        k = int(sys.argv[2])
        check(Path(sys.argv[1]).resolve(), k)
        if "--compact" in sys.argv:
            compact(k)
