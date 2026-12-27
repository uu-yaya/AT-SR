"""从原包生成正式稀疏清单、可观测输入和事后评价层。未独立回放时不发布。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import shutil
import sys
import zlib

from filelock import FileLock
import numpy as np
import yaml

from utils.io import now, need, read, sha
from . import formal_pairs_source as fs
from .formal_pairs import BATCH, PUBLIC, TRUTH, SIZES, version_key, versions
from .inputs import (manifests, whole_window, selection, direction_records, directions,
                     offset_inputs, reconstruction)
from .inputs.acceptance import compare
from .inputs.build import fingerprint
from .inputs.population import offset_plan

PROTOCOL_PIN = "3a9a135b4915452b5844043a2957ee818484ba47ec331fbc55940fd5779c314d"
REGISTRATION_PIN = "380ad4e3d23403eab147729b16a5149cd408c07ac3622c90f6569f464739cfef"
AUDIT_PIN = "8e53b2f00b2d8fe404cce5d8c8672c3c996e9334708be331c8d04edb5165f3b7"


def code():
    inputs = Path(manifests.__file__).parent
    files = [inputs / (k + ".py") for k in (
        "manifests", "streams", "missing", "build", "selection", "population", "offset",
        "directions", "direction_records", "offset_inputs", "whole_window", "reconstruction",
        "paired_checks", "acceptance", "weight_evidence", "b2")]
    files.extend([Path(__file__), Path(fs.__file__), inputs.parent / "formal_pairs.py",
                  fs.ROOT / "utils/readers/anatomy.py"])
    return {str(f.relative_to(fs.ROOT)): sha(f) for f in files}


@lru_cache(maxsize=2)
def context(root, split):
    need(split in SIZES, "Unsupported split")
    protocol = manifests.protocol(root.parent / "protocol.json", clean_only=False)
    reg = fs.pinned(root.parent / "registration.json", REGISTRATION_PIN)
    need(sha(root.parent / "protocol.json") == reg["protocol_sha256"] == PROTOCOL_PIN
         and protocol["version"] == reg["run"] and reg["data"]["C15"] is False
         and not set(protocol["seeds"]) & {0, 1, 412, 45, 975, 680111, reg["bootstrap"]["seed"]},
         "Registration or seed collision")
    for file in (fs.DATASET, fs.MATRIX):
        compare(str(file), sha(file), reg["frozen_dependencies"][str(file.relative_to(fs.ROOT))])
    audit = fs.pinned(root / "source" / "audit.json", AUDIT_PIN)
    need(sha(fs.__file__) == audit["code"] and not audit["synthetic"], "Audit drift")
    src = fs.source(audit["raw"], [split])
    compare("source reader", src.code, audit["adapter"])
    compare("registry", src.version, audit["registry"])
    roster = fs.pinned(root / "source" / f"{split}.json", audit["splits"][split]["roster"])
    compare("roster", [r["name"] for r in roster], src.registry["roster"][split])
    need(len(roster) == SIZES[split], "Roster size")
    evidence = fs.pinned(root / "source" / "b2.json", audit["b2"])
    need(evidence["proof"]["weights_id"] == fs.B2_ID and evidence["choice"]["level"] == "P99.9"
         and len(evidence["version"]["weights"]) == 17, "Incorrect weights")
    m = yaml.safe_load(fs.MATRIX.read_bytes())
    scope = {f"C{v}" for group in m[split].values() for v in group}
    scope.add("C14" if split == "validation" else "C13")
    compare("matrix", {c for c, d in versions(split)}, scope)
    header = dict(schema="atsr.formal.pairs.v1", formal=True, split=split,
                  registration=REGISTRATION_PIN, protocol=PROTOCOL_PIN, sources=AUDIT_PIN,
                  roster=audit["splits"][split]["roster"], b2=audit["b2"],
                  code=code(), precision=directions.PRECISION, size=BATCH,
                  versions=[version_key(*v) for v in versions(split)])
    if split == "test":
        from .formal_pairs import iter_public
        pin = read(root / "pins/validation.json")
        need(pin["state"] == "accepted" and pin["registration"] == REGISTRATION_PIN
             and pin["c14_checked"] == 2319, "Missing C14 validation")
        header["validation"] = sha(root / "pins/validation.json")
    return src, protocol, evidence, roster, header


def make_sparse(clip, pop, key, seed, evidence, failure):
    records = {k: {} for k in ("miss_id", "off_id", "direction_id")}
    masks = {}
    for purpose in (*manifests.SCREENING, "Part-20f"):
        create = whole_window.whole_window if purpose == "Part-20f" else manifests.manifest
        try:
            rec, mask = create(clip, dict(key, purpose=purpose), seed)
        except whole_window.Exhausted as err:
            failure.update(purpose=purpose, attempts=err.attempts)
            raise
        records["miss_id"][rec["miss_id"]] = rec
        masks[purpose] = rec["miss_id"], mask
    screening = [masks[p][0] for p in manifests.SCREENING]
    excluded = [masks[p][1] for p in manifests.SCREENING]
    plan = offset_plan(pop["H"], pop["E"])
    groups = {}
    for group in (["weighted", "uniform"] if key["split"] == "test" else ["weighted"]):
        weights = None
        args = dict(key, purpose=group + "-points")
        chosen = dict(args, seed=seed, screening=screening, eligible=manifests.content(pop["E"]))
        if group == "weighted":
            chosen.update(evidence["version"])
            weights = np.array(chosen["weights"], dtype=np.float64)
        chosen.update(selection.select(pop["E"], excluded, plan, args, seed, weights))
        if chosen["state"] not in {"selected", "skipped"} or chosen["actual"] != plan["N"]:
            failure.update(purpose=args["purpose"], selection=chosen, masks=records["miss_id"])
            raise ValueError(f"{clip.name} {group} positive-plan shortage")
        oid = chosen["off_id"] = fingerprint(chosen)
        binding = dict(key, group=group, seed=seed, purpose=group + "-directions", off_id=oid)
        detail = direction_records.create(clip, chosen, binding, pop["scale"])
        if detail["failed"]:
            failure.update(purpose=binding["purpose"], selection=chosen, directions=detail)
            raise ValueError(f"{clip.name} {group} direction failure")
        records["off_id"][oid] = chosen
        records["direction_id"][detail["direction_id"]] = detail
        groups[group] = detail
    return records, masks, groups


def fields_id(arrays):
    return fingerprint({k: v if k == "anchor" else manifests.content(v) for k, v in arrays.items()})


def materialize(clip, pop, row, masks, groups):
    c = row["condition"]
    miss_id, missing = masks.get(reconstruction.MISSING.get(c), (None, np.zeros_like(clip.observed)))
    row.update(miss_id=miss_id, screening=[])
    obs = dict(observed=clip.observed & ~missing, occupied=clip.occupied, frames=clip.frames,
               persons=clip.persons, anchor=clip.anchor, ball=clip.ball)
    truth = dict(reference=clip.xy, reference_observed=clip.observed, missing=missing)
    if c in manifests.OFFSETS:
        group = groups["uniform" if c == "C13" else "weighted"]
        row.update(multiplier=offset_inputs.AMPLITUDES[c], off_id=group["off_id"],
                   direction_id=group["direction_id"], screening=[masks[p][0] for p in manifests.SCREENING])
        r = offset_inputs.materialize(clip, missing, row["multiplier"], group)
        obs["xy"] = r.xy
        truth.update(offset=r.offset, direction=r.direction)
    else:
        obs["xy"] = clip.xy.copy()
        obs["xy"][missing] = 0
        truth["offset"] = np.zeros_like(missing)
    row.update(observable_id=fields_id(obs), truth_id=fields_id(truth))
    token = row["input_id"] = fingerprint(row)
    obs.update(token=token, ball_frames=clip.anchor + np.arange(-20, 21))
    if "direction" not in truth:
        truth["direction"] = np.zeros_like(clip.xy)
    truth.update(token=token, video=row["video"], anchor=clip.anchor, scale=pop["scale"])
    return obs, truth


def generate_member(src, protocol, evidence, expected, failure):
    split, name = expected["split"], expected["name"]
    clip, pop, actual = fs.clip_for(src, split, name)
    compare(name, actual, expected)
    base = dict(split=split, video=actual["video"], anchor=clip.anchor,
                source_id=actual["source_id"], data=src.version, protocol=protocol["version"])
    samples, sparse, rows = {}, [], []
    for draw, seed in enumerate([None, *protocol["seeds"]]):
        key = dict(base, draw=draw or None)
        failure.update(key, seed=seed)
        masks, groups = {}, {}
        if draw:
            records, masks, groups = make_sparse(clip, pop, key, seed, evidence, failure)
            sparse.append(records)
        for c, d in versions(split):
            if d != key["draw"]:
                continue
            row = dict(key, condition=c, seed=seed)
            samples[version_key(c, d)] = materialize(clip, pop, row, masks, groups)
            rows.append(row)
    return samples, dict(rows=rows, sparse=sparse)


def chunk(root, split, n):
    src, protocol, evidence, roster, header = context(root, split)
    pin = root / "pins" / split / f"{n:04d}.json"
    directory = root / split
    first = BATCH * n
    items = roster[first:first+BATCH]
    plan = dict(batch=n, start=first, count=len(items), header=fingerprint(header))
    if pin.exists():
        prev = read(pin)
        compare("resume", prev["plan"], plan)
        for file, digest in prev["files"].items():
            need(sha(directory / file) == digest, f"Damaged committed chunk {file}")
        return n, "resumed"
    need(shutil.disk_usage(root).free > 15 * 2**30, "Insufficient free space")
    batches, private = [], []
    for r in items:
        failure = dict(sample=r["name"], plan=plan)
        try:
            public_truth, record = generate_member(src, protocol, evidence, r, failure)
        except Exception as err:
            failure.update(reason=str(err))
            fs.freeze(root / "failures" / f"{split}-{n}-{fingerprint(failure)}.json", failure)
            raise
        batches.append(public_truth)
        private.append(record)
    files = {}
    for role, idx, fields in (("public", 0, PUBLIC), ("truth", 1, TRUTH)):
        for key in header["versions"]:
            rows = [v[key][idx] for v in batches]
            need(all(set(r) == fields for r in rows), f"Incorrect projection {role}")
            path = f"{role}/{key}/{n:04d}.npz"
            values = {k: np.stack([r[k] for r in rows]) for k in sorted(fields)}
            files[path] = fs.freeze_file(directory / path, lambda f: np.savez(f, **values))
    # C13 的稀疏材料单存。其回放仅需 common 与 uniform。
    for group in (["common", "weighted", "uniform"] if split == "test" else ["common", "weighted"]):
        subset = []
        for item in private:
            rows = [r for r in item["rows"] if group ==
                    ("uniform" if r["condition"] == "C13" else
                     "weighted" if r["condition"] in manifests.OFFSETS else "common")]
            sparse = []
            for s in item["sparse"]:
                if group == "common":
                    sparse.append({"miss_id": s["miss_id"]})
                else:
                    sparse.append({k: {i: v for i, v in s[k].items() if v["group"] == group}
                                   for k in ("off_id", "direction_id")})
            subset.append(dict(rows=rows, sparse=sparse))
        path = f"private/{group}/{n:04d}.json.zlib"
        data = json.dumps(subset, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        files[path] = fs.freeze_file(directory / path, lambda f: f.write(zlib.compress(data, 1)))
    fs.freeze(pin, dict(plan=plan, files=files))
    return n, "generated"


def run(root, split, workers):
    _, _, _, roster, header = context(root, split)
    directory = root / split
    fs.freeze(directory / "header.json", header)
    count = (len(roster) + BATCH - 1) // BATCH
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(chunk, root, split, i) for i in range(count)]
        for f in futures:
            i, status = f.result()
            print(now(), split, i + 1, "/", count, status, flush=True)
    compare("code after generation", code(), header["code"])
    hashes = [sha(root / "pins" / split / f"{i:04d}.json") for i in range(count)]
    ref = dict(state="generated", header=sha(directory / "header.json"), chunks=hashes,
               records=len(roster)*len(versions(split)))
    print(now(), "generation pin", fs.freeze(root / "pins" / f"{split}-generated.json", ref), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--split", required=True, choices=list(SIZES))
    p.add_argument("--workers", type=int, default=6, choices=range(1, 9))
    opts = p.parse_args()
    root = opts.root.resolve()
    with FileLock(str(root / f"{opts.split}.lock"), timeout=0):
        print(now(), sys.argv, flush=True)
        run(root, opts.split, opts.workers)


if __name__ == "__main__":
    main()
