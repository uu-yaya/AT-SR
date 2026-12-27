"""依据正式输入的实际成员和数组生成表 29 复用清单及图 16 原始数据。无模型、无评分。"""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from io import StringIO
from pathlib import Path
from statistics import mean, stdev
import sys
from time import monotonic

import numpy as np
import yaml

from . import formal_pairs_source as fs
from .formal_pairs import versions, version_key, iter_public, iter_truth, SIZES
from .formal_pairs_generate import REGISTRATION_PIN, AUDIT_PIN
from .inputs.build import fingerprint
from utils.io import now, need, sha


def write_csv(path, rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return fs.freeze_file(path, lambda f: f.write(stream.getvalue().encode("utf-8-sig")))


def crosscheck(root, split, receipt, audit):
    """逐件重新读取投影并检查 token 和名册，计数单位为实际注入点。"""
    roster = fs.pinned(root/"source"/f"{split}.json", audit["splits"][split]["roster"])
    seen, records, dist, membership = set(), [], {}, {}
    c4, overlap, masks = {}, [], {}
    for c, d in versions(split):
        k = version_key(c,d)
        start = monotonic()
        entry = dict(split=split, condition=c, draw=d, clips=0,
                     observed=0, missing=0, e=0, offset=0, zero_missing=0, zero_offset=0)
        tokens, counts = [], np.zeros(17, dtype=np.int64)
        for item, obs, truth in zip(roster, iter_public(root,split,c,d),
                                    iter_truth(root,split,c,d), strict=True):
            token = obs["token"]
            need(token == truth["token"] and token not in seen and
                 obs["anchor"] == truth["anchor"] == item["anchor"] and truth["video"] == item["video"],
                 f"{item['name']} {k} identity")
            seen.add(token)
            tokens.append(token)
            missing, offset = truth["missing"], truth["offset"]
            raw = truth["reference_observed"]
            need(np.array_equal(obs["observed"], raw & ~missing) and not np.any(offset & missing)
                 and int(raw.sum()) == item["observed"], f"{k} visibility")
            miss_n, off_n = int(missing.sum()), int(offset.sum())
            need(off_n == (item["N"] if 3 <= int(c[1:]) <= 13 else 0), "Unexpected target")
            counts += offset.sum((0,1))
            entry["clips"] += 1
            entry["observed"] += item["observed"]
            entry["missing"] += miss_n
            entry["offset"] += off_n
            entry["e"] += item["e"]
            entry["zero_missing"] += int(not miss_n)
            entry["zero_offset"] += int(not off_n)
            identity = item["name"], d
            if split == "test":
                if c in ("C1","C2"):
                    masks[c,identity] = np.packbits(missing).tobytes()
                if c in ("C5","C6","C7"):
                    base = "C2" if c=="C6" else "C1"
                    need(masks[base,identity] == np.packbits(missing).tobytes(), f"{k} missing pair")
            if c == "C4":
                c4[identity] = (token, np.packbits(offset))
            if c == "C13":
                base, packed = c4[identity]
                same = int(np.unpackbits(packed & np.packbits(offset)).sum())
                overlap.append(dict(sample=item["name"], draw=d, C4=base, C13=token,
                                    eligible=item["e"], planned=item["N"], selected_each=off_n,
                                    common_positions=same))
            if c in ("C3","C4","C5","C6","C7","C8","C9","C10","C11","C12"):
                binding = np.packbits(offset).tobytes(), fs.content(truth["direction"])["sha256"]
                need(masks.setdefault(("weighted",identity),binding) == binding, f"{k} offset pair")
        entry["missing_rate"] = entry["missing"]/entry["observed"]
        entry["offset_rate"] = entry["offset"]/entry["e"]
        entry["token_order"] = fingerprint(tokens)
        records.append(entry)
        membership[k] = set(tokens)
        if c in ("C4","C13"):
            dist[k] = counts.tolist()
        print(now(), "projection", split, k, len(tokens), f"{monotonic()-start:.3f}s", flush=True)
    need(len(seen) == receipt["distinct"], "Repeated input")
    return records, dist, membership, overlap


def reuse(split, membership):
    groups = yaml.safe_load(fs.MATRIX.read_bytes())[split]
    if split == "test":
        groups["C13"] = [13]
    result, union = [], set()
    for experiment, conditions in groups.items():
        keys = [version_key(c,d) for c,d in versions(split) if int(c[1:]) in conditions]
        selected = set().union(*(membership[k] for k in keys))
        need(len(selected)==len(keys)*SIZES[split], "Missing versions")
        result.append(dict(split=split, experiment=experiment, versions=len(keys), records=len(selected),
                           reused=len(union & selected), new=len(selected-union), keys=" ".join(keys)))
        union.update(selected)
    if split == "validation":
        need(len(union)==7730 and result[1]["reused"]==5411, "1.3A not contained")
        result.append(dict(split=split, experiment="C14-special", versions=3, records=2319,
                           reused=0, new=2319, keys="C14-1 C14-2 C14-3"))
    else:
        need(len(union)==57491 and [r["versions"] for r in result] == [16,13,13,27,9,16,16,15,10,3],
             "Table 29")
    return result


def figure16(dist, b2):
    choice = b2["choice"]
    counts = choice["counts"]
    raw = [Fraction(a,b) for a,b in zip(choice["exceed"],counts,strict=True)]
    weights = [w/sum(raw) for w in raw]
    need([float(w) for w in weights]==choice["weights"], "Weight precision")
    bars, tvd = [], []
    for c in ("C4","C13"):
        draws = [dist[version_key(c,d)] for d in (1,2,3)]
        for j, name in enumerate(choice["joints"]):
            rates = [row[j]/sum(row) for row in draws]
            bars.append(dict(condition=c, joint=j, name=name, reference=float(weights[j]) if c=="C4" else 1/17,
                             count1=draws[0][j], count2=draws[1][j], count3=draws[2][j],
                             n1=sum(draws[0]), n2=sum(draws[1]), n3=sum(draws[2]),
                             rate1=rates[0], rate2=rates[1], rate3=rates[2],
                             mean=mean(rates), sample_sd=stdev(rates)))
        if c=="C4":
            for row in draws:
                tvd.append(sum(abs(Fraction(row[j],sum(row))-weights[j]) for j in range(17))/2)
    return bars, dict(draws=list(map(float,tvd)), exact=list(map(str,tvd)), mean=float(mean(tvd)),
                      sample_sd=stdev(tvd))


def run(root, refs):
    out = root / "summary"
    audit = fs.pinned(root / "source/audit.json", AUDIT_PIN)
    b2 = fs.pinned(root / "source/b2.json", audit["b2"])
    rows, matrix, files = [], [], {}
    for split in ("validation", "test"):
        receipt = fs.pinned(root/"pins"/f"{split}.json", refs[split])
        need(receipt["state"] == "accepted" and receipt["registration"] == REGISTRATION_PIN, "Unaccepted")
        versions_data, dist, membership, overlap = crosscheck(root, split, receipt, audit)
        rows.extend(versions_data)
        matrix.extend(reuse(split, membership))
        if split == "test":
            need(len(overlap)==4011, "Missing test pairs")
            data, tvd = figure16(dist, b2)
            files["figure16.csv"] = write_csv(out / "figure16.csv", data)
            files["C4_C13_pairs.csv"] = write_csv(out / "C4_C13_pairs.csv", overlap)
            shared = sum(r["common_positions"] for r in overlap)
    files["versions.csv"] = write_csv(out/"versions.csv", rows)
    files["matrix.csv"] = write_csv(out/"matrix.csv", matrix)
    summary = dict(registration=REGISTRATION_PIN, source=AUDIT_PIN, receipts=refs, files=files,
                   code=sha(__file__), metric="input-only", quantitative_validation=7730,
                   extra_C14=2319, quantitative_test=57491, test_pairs=4011,
                   common_selected_positions=shared, C4_tvd=tvd)
    print(now(), summary, fs.freeze(out/"summary.json", summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    args = parser.parse_args()
    print(now(), sys.argv, flush=True)
    run(args.root, dict(validation=args.validation, test=args.test))
