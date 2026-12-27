"""正式 PAD 盲预测与逐批验封。这里只读正式公开人球观测，评分另启进程。"""

import argparse
from io import BytesIO
import os
from pathlib import Path
import time
import zlib

import numpy as np

from utils.io import need, sha, read, save, now
from .formal_pairs import SIZES, iter_public, versions, version_key
from .inputs.build import fingerprint
from . import preflight_pad as pad
from .preflight_calibration import _USAGE
from .pad_contract import checked_bytes, checked_json, detector, ROOT

CAL = "65d90e6b3bfb59e5b996f263ca722422160d5ab8a3a06d9960a9a663ebcb937b"
PAIRS = {
    "validation": "52420d6998def013791013b4a41a3655556fa1c786b2cf77fb52256c1ea49982",
    "test": "ca54f931e826cecc1c8aba2dcecbf6e2045a273ad257c99ba7a3cb88536f46c1",
}
BATCH = 24
G = 1.330834063894972


def params(root, split):
    r = checked_json(root / "calibration.json", CAL)
    index = {
        item["key"]: item for group in ("thresholds", "boundaries") for item in r[group]
    }
    need(
        r["mode"] == "Formal"
        and len(index) == 27
        and index["G/3"]["threshold"] == G
        and {k: fingerprint(v) for k, v in index.items()} == r["index"],
        "Bad calibration",
    )
    goals = (
        ("1.3A",)
        if split == "validation"
        else ("1.1", "1.2", "1.2-fixed", "1.3B", "1.4")
    )
    return {
        name: [
            {k: index[key][k] for k in ("key", "unit", "alpha", "threshold")}
            for key in _USAGE[name]
        ]
        for name in goals
    }


def _flatten(d, prefix=""):
    for k, v in d.items():
        key = prefix + k
        if isinstance(v, dict):
            yield from _flatten(v, key + ":")
        else:
            yield key, np.asarray(v)


def _pack(rows):
    columns = dict(_flatten(rows[0]))
    dtype = [(k, v.dtype, v.shape) for k, v in columns.items()]
    out = np.empty(len(rows), dtype=dtype)
    for idx, row in enumerate(rows):
        flat = dict(_flatten(row))
        need(flat.keys() == columns.keys(), "Different PAD output fields")
        for k, v in flat.items():
            need(
                v.dtype == columns[k].dtype and v.shape == columns[k].shape,
                "Different PAD batch shape",
            )
            out[k][idx] = v
    buffer = BytesIO()
    np.save(buffer, out, allow_pickle=False)
    return zlib.compress(buffer.getvalue(), 1)


def _unpack(payload, n):
    arr = np.load(
        BytesIO(zlib.decompress(payload)), allow_pickle=False, max_header_size=32768
    )
    need(arr.shape == (n,) and arr.dtype.names, "Wrong PAD batch size")
    for record in arr:
        row = {"decisions": {}}
        for field in arr.dtype.names:
            target = row
            *components, key = field.split(":")
            for k in components:
                target = target.setdefault(k, {})
            target[key] = np.asarray(record[field])
        row["token"] = row["B"]["token"].item()
        yield row


def _both(split, c):
    return (split == "test" and c in pad._AB) or (
        split == "validation" and c in {"C0", "C4", "C5"}
    )


def _produce(row, split, c, p):
    b = pad._trace(row, "B")
    rec = dict(B=b, ball=row["ball"], decisions=pad._decisions(b, c, p))
    if _both(split, c):
        rec["A"] = pad._trace(row, "A")
    return rec


def _audit(rec, row, split, c, p):
    need(
        rec["token"] == row["token"] and _both(split, c) == ("A" in rec),
        "Unexpected member",
    )
    need(
        np.array_equal(rec["ball"], row["ball"])
        and np.array_equal(row["ball_frames"][10:30], row["frames"]),
        "Ball mismatch",
    )
    restricted = pad.arrays_id({k: np.asarray(row[k]) for k in pad.VISIBLE})
    for name in ("A", "B") if "A" in rec else ("B",):
        z = rec[name]
        need(
            z["scheme"].item() == name
            and z["token"].item() == row["token"]
            and pad._source(z) == restricted,
            "Restricted observation mismatch",
        )
        pad._check_trace(z, name, G)
    pad._verify_decisions(rec, c, p)


def _paths(root, split, c, draw):
    need(
        (c, draw) in versions(split) and (split != "validation" or c != "C14"),
        "Not quantitative PAD",
    )
    key = version_key(c, draw)
    return root / split / key, root / "pins" / split / (key + ".json")


def _code():
    files = (
        "utils/experiment/formal_pad.py",
        "utils/experiment/formal_pairs.py",
        "utils/experiment/preflight_pad.py",
        "utils/experiment/predict/pad_components.py",
        "utils/experiment/scoring/pad_transitions.py",
    )
    return fingerprint(
        [detector("A"), detector("B"), {k: sha(ROOT / k) for k in files}]
    )


def manifest(root, split, c, draw):
    root = Path(root)
    folder, pin = _paths(root, split, c, draw)
    seal = read(pin)
    r = checked_json(folder / "manifest.json", seal["sha256"])
    need(
        seal["accepted"]
        and r["mode"] == "Formal"
        and r["split"] == split
        and r["condition"] == c
        and r["draw"] == draw
        and r["code"] == _code()
        and r["count"] == SIZES[split]
        and r["calibration"] == CAL
        and r["pairs"] == PAIRS[split]
        and r["params"] == params(root, split)
        and len(r["batches"]) == (SIZES[split] + BATCH - 1) // BATCH,
        "Unverified formal PAD source",
    )
    return r


def _records(root, split, c, draw):
    folder, _ = _paths(Path(root), split, c, draw)
    r = manifest(root, split, c, draw)
    seen = set()
    for i, h in enumerate(r["batches"]):
        n = min(BATCH, r["count"] - BATCH * i)
        raw = checked_bytes(folder / f"{i:04d}.npy.z", h)
        for rec in _unpack(raw, n):
            need(
                rec["token"] not in seen and rec["B"]["scheme"].item() == "B",
                "Wrong PAD record",
            )
            seen.add(rec["token"])
            yield rec
    need(len(seen) == r["count"], "Incomplete PAD source")


def iter_pad(root, split, condition, draw):
    """仅交接本次已验封完整 B 轨迹与原球，不返回消融、评分或逐关节判定。"""
    for rec in _records(root, split, condition, draw):
        yield dict(token=rec["token"], B=rec["B"], ball=rec["ball"])


def run(root, split, c, draw):
    start = time.perf_counter()
    source = root.parent / "pairs"
    need(sha(source / "pins" / f"{split}.json") == PAIRS[split], "Stale formal pairs")
    folder, pin = _paths(root, split, c, draw)
    if pin.exists():
        manifest(root, split, c, draw)
        return
    folder.mkdir(parents=True)
    pin.parent.mkdir(parents=True, exist_ok=True)
    code = _code()
    p = params(root, split)
    public = iter_public(source, split, c, draw)
    batches = []
    size = 0
    count = 0
    from itertools import islice

    while rows := list(islice(public, BATCH)):
        data = [_produce(r, split, c, p) for r in rows]
        path = folder / f"{len(batches):04d}.npy.z"
        payload = _pack(data)
        with path.open("xb") as f:
            f.write(payload)
        from hashlib import sha256

        digest = sha256(payload).hexdigest()
        for rec, row in zip(
            _unpack(checked_bytes(path, digest), len(rows)), rows, strict=True
        ):
            _audit(rec, row, split, c, p)
        count += len(rows)
        size += len(payload)
        batches.append(digest)
    need(count == SIZES[split] and _code() == code, "Size or code changed")
    r = dict(
        mode="Formal",
        time=now(),
        split=split,
        condition=c,
        draw=draw,
        count=count,
        bytes=size,
        calibration=CAL,
        pairs=PAIRS[split],
        params=p,
        code=code,
        numpy=np.__version__,
        batches=batches,
        seconds=time.perf_counter() - start,
        independent_AB=_both(split, c),
        truth_reads=0,
    )
    path = folder / "manifest.json"
    save(path, r)
    save(pin, dict(accepted=True, sha256=sha(path)))
    print(
        now(),
        split,
        c,
        draw,
        count,
        round(r["seconds"], 2),
        size,
        sha(path),
        flush=True,
    )


if __name__ == "__main__":
    command = argparse.ArgumentParser()
    command.add_argument("root", type=Path)
    command.add_argument("split", choices=SIZES)
    command.add_argument("--workers", type=int, default=3)
    args = command.parse_args()
    os.umask(0o077)
    import multiprocessing as mp

    jobs = [
        (args.root, args.split, c, d)
        for c, d in versions(args.split)
        if args.split != "validation" or c != "C14"
    ]
    if args.split == "test":
        jobs.sort(
            key=lambda j: (
                ["C0", "C4", "C5", "C6", "C3", "C7", "C1", "C2", "C14"].index(j[2])
                if j[2] in ("C0", "C4", "C5", "C6", "C3", "C7", "C1", "C2", "C14")
                else 10
            )
        )
    need(1 <= args.workers <= 3, "Worker limit")
    with mp.get_context("spawn").Pool(args.workers) as pool:
        pool.starmap(run, jobs, chunksize=1)
