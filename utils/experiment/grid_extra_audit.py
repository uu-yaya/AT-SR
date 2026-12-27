"""以原始活动标注、逐片段八类分数和物理输入摘要复核原版与补测版。"""

from collections import Counter
from pathlib import Path
import sys
from hashlib import sha256
import json
import numpy as np
from .grid_audit import (
    OUT,
    WORK,
    LEVELS,
    digest,
    raw,
    compare,
    require,
    read,
    predictions,
    table,
)
from .grid_entry import publish


def audit(x):
    target = OUT / "supplement"
    cert = read(target / "final.json")
    counts = OUT / "recognition_rounds.csv"
    contrasts = OUT / "supplement_paired.csv"
    require(
        cert["counts"] == digest(counts) and cert["paired"] == digest(contrasts),
        "Wrong sources",
    )
    training = read(OUT / "training.json")
    data = raw(x, "test", training)
    y = np.array(data["labels"])
    rows = table(counts)
    paired = table(contrasts)
    require(len(rows) == 1320 and len(paired) == 198, "Missing output")
    traces = []
    for k in LEVELS:
        meta = read(target / f"bp{k:03d}.json", cert["arms"][str(k)])
        w = WORK / f"bp{k:03d}"
        base = read(OUT / w.name / "review.json", meta["formal_review"])
        net = read(
            OUT / w.name / "network-output/final.json",
            base["verified_files"]["network-output/final.json"],
        )
        extra = read(w / "supplement/seal.json", meta["prediction_seal"])
        require(
            extra["selection"] == cert["selection"] == base["selection"]
            and extra["model"] == net["origin"]["model_sha256"] == training["model"]
            and extra["tau"] == training["levels"][str(k)]["tau"],
            "Identity",
        )
        idx = read(w / "network-input/index.json", net["origin"]["input_index"])
        tokens = {
            v: read(w / "network-input" / v / "seal.json", h)["tokens"]
            for v, h in idx["pins"].items()
        }
        versions = {}
        for v, h in net["pins"].items():
            path = sha256(json.dumps(v).encode()).hexdigest()
            item = read(w / "network-output" / (path + ".json"), h)
            m, c, *draw = v.split(":")
            versions[c, int(draw[0]) if draw else 0, m] = item
        added = set()
        for version, h in extra["pins"].items():
            p = read(w / "supplement" / (version + ".json"), h)
            for method, z in p["predictions"].items():
                c, d = version.split("-")
                key = c, int(d), method
                require(
                    key not in versions and p["parent"] == idx["pins"][version],
                    "Overlap",
                )
                versions[key] = z
                added.add(key)
        expected = {
            (c, d, m)
            for d in (1, 2, 3)
            for c, ms in [
                ("C3", ["w/o SCG", "Naive-Rep"]),
                ("C4", ["Naive-Rep"]),
                ("C7", ["w/o ITRC", "w/o SCG", "w/o OFMR", "Naive-Rep"]),
            ]
            for m in ms
        }
        require(added == expected and len(versions) == 120, "Supplement design")
        hit = {}
        for row in rows:
            if int(row["bp"]) != k:
                continue
            c, d, m = row["condition"], int(row["draw"]), row["method"]
            key = c, d, m
            require(
                key not in hit
                and row["source"] == ("supplement" if key in added else "Formal"),
                "Duplicate or mislabelled version",
            )
            z = versions[key]
            hit[key] = predictions(z["rows"], tokens[f"{c}-{d}" if d else c]) == y
            compare(row, {"correct": sum(hit[key]), "n": len(y)}, str(key))
        require(len(hit) == 120, "Missing count")
        names = {
            "Clean": "C0",
            "Off-1L": "C3",
            "Off-2L": "C4",
            "Rand + Off-1L": "C7",
            "Rand + Off-2L": "C5",
            "Part-5f + Off-2L": "C6",
            "Part-20f": "C14",
        }
        for row in paired:
            if int(row["bp"]) != k:
                continue
            c = names[row["condition"]]
            dif = np.concatenate(
                [
                    hit[c, i, "AT-SR"].astype(int)
                    - hit[c, i, row["method"]].astype(int)
                    for i in ([0] if c == "C0" else [1, 2, 3])
                ]
            )
            compare(
                row,
                dict(
                    n=dif.size,
                    PF=np.count_nonzero(dif == 1),
                    NF=np.count_nonzero(dif == -1),
                    delta_pp=dif.mean() * 100,
                ),
                "Contrast",
            )
        for c in ["C3", "C4", "C7"]:
            changes = Counter()
            for d in [1, 2, 3]:
                a, b = (versions[c, d, m] for m in ("Naive-Rep", "w/o SCG"))
                for aa, bb, hh, gg in zip(
                    a["rows"], b["rows"], a["inputs"], b["inputs"], strict=True
                ):
                    changes.update(
                        input_diff=int(hh != gg),
                        score_diff=int(aa["scores"] != bb["scores"]),
                        class_diff=int(aa["prediction"] != bb["prediction"]),
                    )
            traces.append(dict(bp=k, condition=c, n=4011, **changes))
    print(
        "AUDIT",
        publish(
            target / "audit.json",
            dict(
                status="passed",
                source=digest(target / "final.json"),
                code=digest(Path(__file__)),
                versions=1320,
                added=231,
                paired=198,
                naive_vs_no_scg=traces,
            ),
        ),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
