"""独立回放正式输入。只读原包、独立摘要和三层材料，不取随机数。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
import zlib

from filelock import FileLock
import numpy as np

from utils.io import now, need, read, sha
from . import formal_pairs_source as fs
from .formal_pairs import (BATCH, SIZES, PUBLIC, TRUTH, load_arrays, versions, version_key)
from .formal_pairs_generate import context, REGISTRATION_PIN, AUDIT_PIN
from .inputs import manifests, paired_checks, reconstruction, selection
from .inputs.acceptance import compare
from .inputs.build import fingerprint
from .inputs.population import offset_plan


def validate_mask(clip, row, purpose, record):
    mask = reconstruction.restore_mask(clip, row, record, purpose)
    slots = np.flatnonzero(clip.occupied).tolist()
    compare("slots", record["slots"], slots)
    compare("observations", record["observations"], int(clip.observed.sum()))
    compare("added", record["added"], np.argwhere(mask.transpose(1, 2, 0)).tolist())
    if purpose == "Rand":
        compare("Rand regions", record["regions"], [])
        return mask
    length = 5 if purpose == "Part-5f" else 20

    def check_regions(regions):
        need(len(regions) == len({(r["slot"], r["part"]) for r in regions}) == len(slots),
             "Expected n distinct slot/part choices from 5n")
        positions = np.zeros_like(mask)
        for r in regions:
            m, t = r["slot"], r["start"]
            need(m in slots and r["part"] in manifests.PART_NAMES and
                 0 <= t <= 20 - length and r["length"] == length, "Invalid region")
            joints = manifests.PART_JOINTS[manifests.PART_NAMES.index(r["part"])]
            positions[t:t+length, m, joints] = True
        return positions & clip.observed

    paired_checks.equal("region mask", check_regions(record["regions"]), mask)
    if purpose == "Part-20f":
        n = record["attempt_count"]
        need(n == len(record["attempts"]) and (1 <= n <= 512 if slots else not n),
             "Invalid C14 attempt count")
        for index, r in enumerate(record["attempts"], 1):
            trial = check_regions(r["regions"])
            lost = np.flatnonzero(clip.occupied & ~(clip.observed & ~trial).any((0, 2))).tolist()
            need(r["attempt"] == index and lost == r["lost"] and bool(lost) == (index != n),
                 "Incorrect C14 rejection")
        if n:
            compare("accepted C14 regions", record["attempts"][-1]["regions"], record["regions"])
        paired_checks.equal("C14 occupancy", (clip.observed & ~mask).any((0, 2)), clip.occupied)
    return mask


def check_sparse(clip, pop, rows, records, evidence, scope):
    for kind, values in records.items():
        for i, r in values.items():
            need(i == r[kind] == fingerprint({k:v for k,v in r.items() if k != kind}),
                 f"Manifest drift {kind} {i}")
    screen = {}
    mask_rows = records["miss_id"]
    masks = {}
    for i, r in mask_rows.items():
        purpose = r["purpose"]
        masks[purpose] = validate_mask(clip, rows[0], purpose, r)
        screen[purpose] = i
    need(set(masks) == {"Rand", "Part-5f", "Part-20f"} and len(mask_rows) == 3, "Mask set")
    plan = offset_plan(pop["H"], pop["E"])
    groups = {}
    stats = []
    for i, item in records["off_id"].items():
        g = item["group"]
        need(item["purpose"] == g+"-points" and g not in groups and
             item["state"] in {"selected", "skipped"} and not item["shortage"], "Invalid selection")
        compare("plan", {k:item[k] for k in plan}, plan)
        compare("screening", item["screening"], [screen[p] for p in manifests.SCREENING])
        weights = None
        if g == "weighted":
            compare("P99.9", {k:item[k] for k in evidence["version"]}, evidence["version"])
            weights = np.asarray(item["weights"])
        else:
            need(g == "uniform" and not any(k.startswith("weight") or k == "b2" for k in item),
                 "Uniform group depends on weights")
        n = item["attempt_count"]
        need(n == len(item["attempts"]) and (1 <= n <= 512 if plan["N"] else not n),
             "Invalid attempt count")
        pool = (pop["E"] & ~(masks["Rand"] | masks["Part-5f"])).transpose(1,2,0)
        for index, attempt in enumerate(item["attempts"], 1):
            probs, left, _ = selection.step_probabilities(pool, attempt["order"], weights, False)
            compare("conditional probability", probs, attempt["conditional"])
            need(attempt["attempt"] == index and attempt["shortage"] == plan["N"]-len(probs)
                 and ((index == n and not attempt["shortage"]) or
                      (index < n and plan["N"] > item["bounds"]["lower"]
                       and attempt["shortage"] > 0 and not left.any())), "Rule for retry")
        counts = np.bincount([j for _,j,_ in item["points"]], minlength=17).tolist()
        compare("joint counts", counts, item["selected_by_joint"])
        directions = [r for r in records["direction_id"].values() if r["off_id"] == i]
        need(len(directions) == 1 and directions[0]["purpose"] == g+"-directions", "Direction identity")
        groups[g] = i, directions[0]["direction_id"]
        stats.append(dict(sample=clip.name, draw=item["draw"], group=g, plan=plan["N"],
                          pool=item["pool"]["size"], counts=counts,
                          retries=item["retries"], direction_retries=directions[0]["retries"],
                          mask_retries=mask_rows[screen["Part-20f"]]["retries"]))
    need(set(groups) == scope and len(records["direction_id"]) == len(groups), "Offset group set")
    if len(groups) == 2:
        a, b = [records["off_id"][groups[k][0]] for k in ("weighted", "uniform")]
        for k in ("e","N","actual","screening","pool"):
            compare("C4/C13 "+k, a[k], b[k])
    for row in rows:
        c = row["condition"]
        compare("paired missing", row["miss_id"], screen.get(reconstruction.MISSING.get(c)))
        if c in manifests.OFFSETS:
            group = "uniform" if c == "C13" else "weighted"
            compare("paired offset", (row["off_id"], row["direction_id"]), groups[group])
    return stats


def archive(path, digest):
    data = path.read_bytes()
    need(not path.is_symlink() and sha256(data).hexdigest() == digest, f"Damaged archive {path}")
    return json.loads(zlib.decompress(data))


def validate_stored(row, pop, obs, truth, packed, index):
    # 先按 P0 核核心观测及真值，再查 41 帧时间轴、原始尺度和完整身份。
    obs.update(token=row["input_id"], ball_frames=np.arange(row["anchor"]-20,row["anchor"]+21))
    truth.update(token=row["input_id"], scale=pop["scale"], video=row["video"], anchor=row["anchor"])
    if "direction" not in truth:
        truth["direction"] = np.zeros_like(truth["reference"])
    for expected, data in zip((obs, truth), packed, strict=True):
        compare("fields", set(data), set(expected))
        for key, value in expected.items():
            actual = data[key][index]
            paired_checks.equal(key, actual, value)
            need(np.asarray(actual).tobytes() == np.asarray(value).tobytes(), f"Byte mismatch {key}")


def validate_member(d, expected, src, protocol, evidence, private, packed, scope, traces):
    split, name = expected["split"], expected["name"]
    clip, pop, actual = fs.clip_for(src, split, name)
    compare(name, actual, expected)
    rows = [r for group in private.values() for r in group[d]["rows"]]
    lookup = {(r["condition"], r["draw"]): r for r in rows if
              not (scope == {"uniform"} and r["condition"] != "C13")}
    expected_keys = versions(split) if scope != {"uniform"} else [("C13", i) for i in (1,2,3)]
    need(set(lookup) == set(expected_keys) and (len(rows) == len(lookup) or scope == {"uniform"}),
         f"{name} incomplete row set")
    tokens, stats = [], []
    for draw, seed in enumerate([None, *protocol["seeds"]]):
        batch = [lookup[c,d] for c,d in expected_keys if d == (draw or None)]
        records = {}
        if draw:
            for group in private.values():
                for kind, items in group[d]["sparse"][draw-1].items():
                    current = records.setdefault(kind, {})
                    need(not current.keys() & items.keys(), "Duplicate sparse key")
                    current.update(items)
            stats.extend(check_sparse(clip, pop, batch, records, evidence, scope))
        for row in batch:
            axes = dict(split=split, video=expected["video"], anchor=expected["anchor"], draw=draw or None,
                        seed=seed, source_id=expected["source_id"], data=src.version,
                        protocol=protocol["version"])
            compare(name+" axes", {k:row[k] for k in axes}, axes)
            need(fingerprint({k:v for k,v in row.items() if k!="input_id"}) == row["input_id"],
                 f"{name} input_id")
            key = version_key(row["condition"], row["draw"])
            # 每一个版本都从原包和稀疏记录独立重建，包括重复使用的七档落点。
            obs, truth = reconstruction.reconstruct(clip, pop, row, records)
            validate_stored(row, pop, obs, truth, packed[key], d)
            tokens.append(row["input_id"])
            if split == "validation" and row["condition"] == "C14":
                info, arrays = src.check_window(obs["xy"], obs["observed"], obs["occupied"],
                                                obs["ball"][10:30])
                need(not np.any(truth["missing"] & ~arrays["no_endpoints"]), "C14 endpoint")
                traces.append((dict(info, token=row["input_id"], sample=name, draw=draw), arrays))
    return tokens, stats


def replay_chunk(root, split, n, digest, scope):
    src, protocol, evidence, roster, header = context(root, split)
    directory = root / split
    first = n * BATCH
    items = roster[first:first+BATCH]
    pin = fs.pinned(root / "pins" / split / f"{n:04d}.json", digest)
    compare("plan", pin["plan"], dict(batch=n, start=first, count=len(items), header=fingerprint(header)))
    files = pin["files"]
    private, packed = {}, {}
    for group in sorted(scope | {"common"}):
        file = f"private/{group}/{n:04d}.json.zlib"
        private[group] = archive(directory / file, files[file])
        need(len(private[group]) == len(items), "Sparse member count")
    for c, draw in versions(split):
        if scope == {"uniform"} and c != "C13":
            continue
        key = version_key(c, draw)
        packed[key] = []
        for role, fields in (("public",PUBLIC), ("truth",TRUTH)):
            file = f"{role}/{key}/{n:04d}.npz"
            data = load_arrays(directory / file, files[file], fields)
            need(all(len(a) == len(items) for a in data.values()), f"{file} count")
            packed[key].append(data)
    tokens, stats, traces = [], [], []
    for d, item in enumerate(items):
        ids, detail = validate_member(d, item, src, protocol, evidence, private, packed, scope, traces)
        tokens.extend(ids)
        stats.extend(detail)
    detail = dict(chunk=digest, replayed=len(tokens), tokens=fingerprint(tokens),
                  selections=stats, c14=[info for info,_ in traces])
    if traces:
        arrays = {f"{j}_{k}": v for j,(_,fields) in enumerate(traces) for k,v in fields.items()}
        file = root / "review" / split / f"{n:04d}-c14.npz"
        detail["traces"] = fs.freeze_file(file, lambda f: np.savez_compressed(f, **arrays))
    report_dir = "review" if scope != {"uniform"} else "review-c13"
    receipt = fs.freeze(root / report_dir / split / f"{n:04d}.json", detail)
    return n, tokens, receipt, len(traces), stats, files


def replay(root, split, pin, workers):
    _, _, _, roster, header = context(root, split)
    generated = fs.pinned(root / "pins" / f"{split}-generated.json", pin)
    compare("generation header", fs.pinned(root / split / "header.json", generated["header"]), header)
    hashes = generated["chunks"]
    need(len(hashes) == (SIZES[split]+BATCH-1)//BATCH, "Missing chunks")
    scope = {"weighted", "uniform"} if split == "test" else {"weighted"}
    seen, receipts, totals, members = set(), [], Counter(), []
    manifests_by_role = {r: {k: [] for k in header["versions"]} for r in ("public","truth")}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(replay_chunk, root, split, n, digest, scope)
                   for n, digest in enumerate(hashes)]
        for future in futures:
            n, tokens, receipt, n_trace, stats, files = future.result()
            need(len(tokens) == len(set(tokens)) and not seen.intersection(tokens), "Duplicate tokens")
            seen.update(tokens)
            receipts.append(receipt)
            totals["c14_checked"] += n_trace
            for s in stats:
                group = s["group"]
                totals[f"{group}_selections"] += 1
                totals[f"{group}_positions"] += sum(s["counts"])
                for k in ("retries", "direction_retries", "mask_retries"):
                    if k != "mask_retries" or group == "weighted":
                        totals[k] += s[k]
            for role, versions_for_role in manifests_by_role.items():
                for key, digests in versions_for_role.items():
                    digests.append(files[f"{role}/{key}/{n:04d}.npz"])
            print(now(), split, n + 1, "/", len(hashes), "replayed", len(seen), flush=True)
    need(len(seen) == generated["records"] == len(roster)*len(versions(split)), "Coverage mismatch")
    need(totals["c14_checked"] == (2319 if split == "validation" else 0), "Validation C14 incomplete")
    for group in scope:
        need(totals[f"{group}_selections"] == 3*len(roster) and
             totals[f"{group}_positions"] == 3*sum(r["N"] for r in roster), "Selection target")
    binding = dict(split=split, registration=REGISTRATION_PIN)
    projections = {role: fs.freeze(root / split / f"{role}.json",
                                  dict(binding, role=role, versions=values))
                   for role, values in manifests_by_role.items()}
    receipt = dict(binding, state="accepted", source=AUDIT_PIN, generated=pin,
                   replay_code=sha(__file__), chunks=receipts,
                   quantitative=7730 if split=="validation" else 57491,
                   distinct=len(seen), manifest_replay=len(seen), observable_replay=len(seen),
                   truth_replay=len(seen), **projections, **totals)
    if split == "validation":
        from utils.readers.volleyball_features import feature_versions
        receipt["c14_code"] = feature_versions()
    digest = fs.freeze(root / "pins" / f"{split}.json", receipt)
    print(now(), split, "accepted", digest, len(seen), totals, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--split", required=True, choices=list(SIZES))
    p.add_argument("--generated-sha256", required=True)
    p.add_argument("--workers", type=int, default=6, choices=range(1, 9))
    opts = p.parse_args()
    root = opts.root.resolve()
    with FileLock(str(root / f"{opts.split}.lock"), timeout=0):
        print(now(), sys.argv, flush=True)
        replay(root, opts.split, opts.generated_sha256, opts.workers)


if __name__ == "__main__":
    main()
