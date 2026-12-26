"""固定封存后对大幅修改及两档全局方案的净差值作描述性核对，不改变门控。"""

from collections import defaultdict
import numpy as np
from ws_sor import BASE, ARMS, paths
from ws_trace import rows, table
from utils.io import sha, verify_files, read, need, save


def run(work, out):
    verify_files(out, read(out / "receipt.json")["files"])
    verify_files(BASE, read(BASE / "inputs.json")["files"])
    need(
        read(out / "seal.json")["files"] == sha(work / "sealed.csv"),
        "Changed decisions",
    )
    raw = {(r["arm"], int(r["version"])): r for r in rows(out / "rounds.csv")}
    logs = defaultdict(list)
    parts = defaultdict(lambda: np.zeros(4))
    for i, (entry, public, private) in enumerate(
        zip(
            rows(work / "sealed.csv"),
            rows(BASE / "public.csv"),
            rows(BASE / "private.csv"),
            strict=True,
        )
    ):
        file = work / "sealed" / f"{i:04d}.npz"
        src = BASE / "public" / f"{i:04d}.npy"
        truth = BASE / "truth" / file.name
        need(
            sha(file) == entry["sha256"]
            and sha(src) == public["sha256"]
            and sha(truth) == private["sha256"],
            "Changed file",
        )
        xy = np.load(src, allow_pickle=False)
        with (
            np.load(file, allow_pickle=False) as rec,
            np.load(truth, allow_pickle=False) as tr,
        ):
            a, v, t, p, j = rec["idx"].astype(np.intp).T
            ok = rec["accepted"]
            take = ok & (v == 0)
            px = np.linalg.norm(
                rec["candidate"][take] - xy[0, t[take], p[take], j[take]], axis=1
            )
            code = rec["branch"][take]
            for k, name in enumerate(ARMS):
                for fallback in [False, True]:
                    logs[name, fallback].append(
                        px[(a[take] == k) & ((code == 3) == fallback) & (px > 1e-6)]
                    )
            selected = ok & (a % 2 == 0) & (v <= 6) & tr["truth"][v, t - 2, p, j]
            a, v, t, p, j = (x[selected] for x in (a, v, t, p, j))
            scale = tr["scale"][p]
            recovered = (
                np.linalg.norm(rec["candidate"][selected] - xy[0, t, p, j], axis=1)
                / scale
            )
            before = np.linalg.norm(xy[v, t, p, j] - xy[0, t, p, j], axis=1) / scale
            pos = np.ravel_multi_index((v, t, p, j), (7, 41, 12, 17))
            # 先按同一人工偏移点对齐。任一侧不写回时用该点实际输入误差。
            unique_pos, ix = np.unique(pos, return_inverse=True)
            used = np.zeros((2, len(unique_pos)), bool)
            delta = np.zeros((2, len(unique_pos)))
            group = np.empty(len(unique_pos), int)
            group[ix] = v
            used[a // 2, ix] = True
            delta[a // 2, ix] = recovered - before
            diff = delta[1] - delta[0]
            for label, sel in [
                ("only_004", used[0] & ~used[1]),
                ("only_005", used[1] & ~used[0]),
                ("both", used[0] & used[1]),
            ]:
                for version in range(1, 7):
                    changes = diff[sel & (group == version)]
                    parts[version, label] += [
                        len(changes),
                        np.count_nonzero(changes < -1e-6),
                        np.count_nonzero(changes > 1e-6),
                        changes.sum(),
                    ]
    clean = []
    for name in ARMS:
        n = 0
        for fallback in (False, True):
            vals = np.concatenate(logs[name, fallback])
            n += len(vals)
            clean.append(
                dict(
                    arm=name,
                    evidence="none" if fallback else "available",
                    modified=len(vals),
                    median_px=float(np.median(vals)) if len(vals) else None,
                    p95_px=float(np.quantile(vals, 0.95)) if len(vals) else None,
                    sum_px=float(vals.sum()),
                )
            )
        need(n == int(raw[name, 0]["modified"]), "Incomplete clean partition")
    detail = []
    for version in range(1, 7):
        ref = raw["G004", version]
        total = 0
        for key in ("only_004", "only_005", "both"):
            n, better, worse, diff = parts[version, key]
            total += diff
            detail.append(
                dict(
                    condition=ref["condition"],
                    draw=ref["draw"],
                    subset=key,
                    points=int(n),
                    lower_error_005=int(better),
                    higher_error_005=int(worse),
                    delta_nme_contribution=diff / int(ref["targets"]),
                )
            )
        need(
            abs(
                total / int(ref["targets"])
                - (float(raw["G005", version]["nme_off"]) - float(ref["nme_off"]))
            )
            < 1e-10,
            "Inconsistent NME contrast",
        )
    table(out / "clean_by_evidence.csv", clean)
    table(out / "paired_contributions.csv", detail)
    save(
        out / "diagnostics.json",
        dict(
            exploratory=True,
            code=sha(__file__),
            source=sha(out / "receipt.json"),
            outputs={
                n: sha(out / n)
                for n in ("clean_by_evidence.csv", "paired_contributions.csv")
            },
        ),
    )


if __name__ == "__main__":
    run(*paths())
