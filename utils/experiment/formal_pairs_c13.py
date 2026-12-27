"""已验收正式混合批次的 C13 独立回放。复验不访问 B2、加权记录和其他版本。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import sys
import zlib

from utils.io import now, need, sha
from . import formal_pairs_source as fs
from .formal_pairs import BATCH, PUBLIC, TRUTH, SIZES, load_arrays, version_key
from .formal_pairs_generate import AUDIT_PIN, REGISTRATION_PIN, PROTOCOL_PIN, context
from .formal_pairs_replay import archive, validate_mask, validate_stored
from .inputs import manifests, reconstruction
from .inputs.acceptance import compare
from .inputs.build import fingerprint


def seal_chunk(root, n, digest):
    pin = fs.pinned(root / "pins" / "test" / f"{n:04d}.json", digest)
    files = pin["files"]
    directory = root / "test"
    for path, item in files.items():
        need(sha(directory / path) == item, f"Damaged mix {path}")
    overlays = {}
    for group in ("common", "uniform"):
        file = f"private/{group}/{n:04d}.json.zlib"
        overlays[group] = archive(directory / file, files[file])
    rows = []
    for common, uniform in zip(overlays["common"], overlays["uniform"], strict=True):
        selected = uniform["rows"]
        need([r["condition"] for r in selected] == ["C13"] * 3, "Nonuniform projection")
        masks = []
        for row, sparse in zip(selected, common["sparse"], strict=True):
            masks.append({k: sparse["miss_id"][k] for k in row["screening"]})
        rows.append(masks)
    data = json.dumps(rows, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    maskfile = root / "c13" / f"{n:04d}.json.zlib"
    return dict(masks=fs.freeze_file(maskfile, lambda f: f.write(zlib.compress(data, 1))),
                original=digest, files={k:v for k,v in files.items()
                                        if k.startswith(("private/uniform/", "public/C13-", "truth/C13-"))})


def seal(root, mixed, workers):
    accepted = fs.pinned(root / "pins/test.json", mixed)
    need(accepted["state"] == "accepted" and accepted["distinct"] == 57491
         and accepted["registration"] == REGISTRATION_PIN, "Expected accepted mixed batch")
    _, _, _, _, header = context(root, "test")
    generated = fs.pinned(root / "pins/test-generated.json", accepted["generated"])
    compare("header", fs.pinned(root / "test/header.json", generated["header"]), header)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(seal_chunk, root, n, item) for n,item in enumerate(generated["chunks"])]
        chunks = [t.result() for t in tasks]
    snapshot = dict(mixed=mixed, versions=["C13-1", "C13-2", "C13-3"], chunks=chunks,
                    registration=REGISTRATION_PIN, sources=AUDIT_PIN, code=sha(__file__))
    return fs.freeze(root / "pins/c13.json", snapshot)


@lru_cache(maxsize=1)
def independent_context(root):
    audit = fs.pinned(root / "source/audit.json", AUDIT_PIN)
    test = fs.pinned(root / "source/test.json", audit["splits"]["test"]["roster"])
    src = fs.source(audit["raw"], ["test"])
    compare("roster", [r["name"] for r in test], src.registry["roster"]["test"])
    compare("adapter", src.code, audit["adapter"])
    protocol = fs.pinned(root.parent / "protocol.json", PROTOCOL_PIN)
    return src, test, protocol


def replay_chunk(root, n, chunk):
    src, test, protocol = independent_context(root)
    items = test[n*BATCH:(n+1)*BATCH]
    directory = root / "test"
    files = chunk["files"]
    common = archive(root / "c13" / f"{n:04d}.json.zlib", chunk["masks"])
    file = f"private/uniform/{n:04d}.json.zlib"
    records = archive(directory / file, files[file])
    packed = {}
    for draw in (1, 2, 3):
        key = version_key("C13", draw)
        packed[draw] = []
        for role, fields in (("public", PUBLIC), ("truth", TRUTH)):
            file = f"{role}/{key}/{n:04d}.npz"
            values = load_arrays(directory / file, files[file], fields)
            need(all(len(v) == len(items) for v in values.values()), "Projection size")
            packed[draw].append(values)
    tokens = []
    for d, (item, batch, masks) in enumerate(zip(items, records, common, strict=True)):
        clip, pop, actual = fs.clip_for(src, "test", item["name"])
        compare("source", item, actual)
        for draw, (r, sparse, screen) in enumerate(zip(batch["rows"], batch["sparse"], masks, strict=True), 1):
            need(r["condition"] == "C13" and r["draw"] == draw and r["split"] == "test"
                 and r["source_id"] == item["source_id"] and r["data"] == src.version
                 and r["video"] == item["video"] and r["anchor"] == item["anchor"]
                 and r["protocol"] == protocol["version"] and r["seed"] == protocol["seeds"][draw-1]
                 and r["input_id"] == fingerprint({k:v for k,v in r.items() if k!="input_id"}),
                 "Uniform identity")
            selection = sparse["off_id"][r["off_id"]]
            need(selection["group"] == "uniform" and not any(k.startswith("weight") or k == "b2"
                                                             for k in selection), "Weighted projection")
            for k, name in zip(r["screening"], manifests.SCREENING, strict=True):
                validate_mask(clip, r, name, screen[k])
            obs, truth = reconstruction.reconstruct(clip, pop, r, dict(sparse, miss_id=screen))
            validate_stored(r, pop, obs, truth, packed[draw], d)
            tokens.append(r["input_id"])
    return tokens


def replay(root, mixed, projection, workers, *, condition="C13"):
    need(condition == "C13", "Only C13 can be replayed independently")
    snap = fs.pinned(root / "pins/c13.json", projection)
    need(snap["mixed"] == mixed and snap["code"] == sha(__file__)
         and snap["registration"] == REGISTRATION_PIN and snap["sources"] == AUDIT_PIN,
         "Mismatched projection")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(replay_chunk,root,n,chunk) for n,chunk in enumerate(snap["chunks"])]
        tokens = [token for task in tasks for token in task.result()]
    need(len(tokens) == len(set(tokens)) == 3 * SIZES["test"], "Projection coverage")
    return fs.freeze(root / "pins/c13-replay.json", dict(mixed=mixed, projection=projection,
                     checked=len(tokens), tokens=fingerprint(tokens), state="accepted", scope="C13 only"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--mixed", required=True)
    p.add_argument("--workers", type=int, default=5, choices=range(1,9))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--seal", action="store_true")
    g.add_argument("--projection")
    opts = p.parse_args()
    print(now(), sys.argv, flush=True)
    if opts.seal:
        print(now(), "projection", seal(opts.root, opts.mixed, opts.workers), flush=True)
    else:
        print(now(), "replay", replay(opts.root, opts.mixed, opts.projection, opts.workers), flush=True)
