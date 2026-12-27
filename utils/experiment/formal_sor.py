"""正式 SOR 盲预测和完整 SCG 向缺失恢复的只读交接。单份输入独立验封。"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys
from time import monotonic, sleep
from uuid import uuid4
import zlib

import numpy as np
from . import formal_pad
from atsr.pipeline import _config
from utils.io import need, now, read, save, sha
from . import formal_pairs as pairs, preflight_sor as stages, sor_topk as topk_checks
from .inputs.build import fingerprint
from .pad_contract import ROOT, checked_json
from .predict import sor, sor_topk
from .scoring import sor_gates, sor_stage, sor_sweep, sor_writeback

SCHEMA = "atsr.formal.sor.v1"
BASE = (20, 12, 17, 2)


def versions(split):
    need(split in ("test", "validation"), "Unknown SOR split")
    cs = [0, 3, 4, 5] if split == "validation" else [0, 5, 6, 7, 1, 2, 14, 4, 3]
    return [(f"C{c}", d) for c in cs for d in ((1, 2, 3) if c else (None,))]


def scope(split, c, d):
    need((c, d) in versions(split), "Out of SOR scope")
    return (
        "A2"
        if split == "validation"
        else "F07"
        if c in stages._EXTRA
        else "C7"
        if c == "C7"
        else "P2"
    )


def source(root, split, c, d):
    cfg = _config()
    need(
        cfg["offset"]["max_span"] == 6
        and cfg["gate"]["threshold"] == 0.18359375
        and cfg["detector"]["threshold"] == formal_pad.G,
        "Changed frozen parameters",
    )
    key = pairs.version_key(c, d)
    files = [
        "utils/experiment/" + s + ".py"
        for s in (
            "formal_pad",
            "formal_pairs",
            "formal_sor",
            "preflight_pad",
            "preflight_sor",
            "sor_topk",
            "predict/sor_topk",
            "scoring/sor_stage",
            "scoring/sor_writeback",
            "scoring/sor_gates",
            "scoring/sor_sweep",
            "scoring/sor_blce",
            "scoring/sor_references",
        )
    ]
    return dict(
        schema=SCHEMA,
        split=split,
        condition=c,
        draw=d,
        source=scope(split, c, d),
        members=pairs.SIZES[split],
        registration=sha(root.parent / "registration.json"),
        pairs=sha(root.parent / "pairs" / "pins" / (split + ".json")),
        pad=sha(root.parent / "pad" / "pins" / split / (key + ".json")),
        computation=stages._version(),
        files={p: sha(ROOT / p) for p in files},
    )


def pack(row):
    """无 pickle 记录。多份 Xoff 共用一份位模式，按位异或压缩，保留所有浮点位。"""
    blocks = []
    base = None

    def encode(x):
        nonlocal base
        if isinstance(x, dict):
            return {k: encode(v) for k, v in x.items()}
        if isinstance(x, str):
            return x
        a = np.asarray(x)
        need(a.dtype.kind in "fiubU", "Invalid record type")
        diff = False
        if a.dtype == np.float64 and a.shape[-4:] == BASE:
            raw = a.view(np.uint64)
            if base is None:
                base = raw.reshape(-1, *BASE)[0]
                blocks.append(base.tobytes())
            a = raw ^ base
            diff = True
        blocks.append(a.tobytes())
        return [np.asarray(x).dtype.str, list(a.shape), diff]

    header = json.dumps(encode(row), separators=(",", ":")).encode()
    return zlib.compress(header + b"\n" + b"".join(blocks), 1)


def unpack(payload):
    header, raw = zlib.decompress(payload).split(b"\n", 1)
    base = None
    pos = 0

    def decode(x):
        nonlocal base, pos
        if isinstance(x, dict):
            return {k: decode(v) for k, v in x.items()}
        if isinstance(x, str):
            return x
        dtype, shape, diff = x
        dt = np.dtype(dtype)
        need(dt.kind in "fiubU", "Invalid binary field")
        if diff and base is None:
            base = np.frombuffer(
                raw, np.uint64, count=int(np.prod(BASE)), offset=pos
            ).reshape(BASE)
            pos += base.nbytes
        a = np.frombuffer(raw, dt, count=int(np.prod(shape)), offset=pos).reshape(shape)
        pos += a.nbytes
        return (a.view(np.uint64) ^ base).view(np.float64) if diff else a

    result = decode(json.loads(header))
    need(pos == len(raw), "Unregistered payload")
    return result


class Writer:
    def __init__(self, path):
        self.stream = path.open("xb")
        self.path = path
        self.digest = sha256()

    def add(self, row):
        b = pack(row)
        self.stream.write(struct.pack("<I", len(b)))
        self.stream.write(b)
        self.digest.update(sha256(b).digest())

    def seal(self):
        self.stream.close()
        return dict(sha256=sha(self.path), records=self.digest.hexdigest())


def rows(path, ref, n):
    need(path.resolve() == path and sha(path) == ref["sha256"], "Changed SOR records")
    check = sha256()
    with path.open("rb") as stream:
        for _ in range(n):
            size = struct.unpack("<I", stream.read(4))[0]
            need(size < 2**24, "Invalid SOR block")
            payload = stream.read(size)
            check.update(sha256(payload).digest())
            yield unpack(payload)
        need(
            check.hexdigest() == ref["records"] and not stream.read(1),
            "SOR row chain mismatch",
        )


def checked(root, split, c, d):
    root = Path(root).resolve()
    key = pairs.version_key(c, d)
    scope(split, c, d)
    pin = read(root / "pins" / split / (key + ".json"))
    folder = root / "runs" / split / key / pin["attempt"]
    need(
        folder.resolve() == folder and folder.parent == root / "runs" / split / key,
        "Unexpected run",
    )
    seal = checked_json(folder / "seal.json", pin["sha256"])
    need(
        seal["attempt"] == pin["attempt"] and seal["meta"] == source(root, split, c, d),
        "Wrong SOR source",
    )
    return folder, seal


def iter_full(root, split, condition, draw):
    need(split == "test", "Only the complete test SCG is handed off")
    folder, seal = checked(root, split, condition, draw)
    tokens = []
    for r in rows(folder / "full.bin", seal["files"]["full"], pairs.SIZES[split]):
        need(
            r.keys() == {"token", "xoff", "accepted"}
            and r["xoff"].shape == BASE
            and r["accepted"].shape == BASE[:-1]
            and r["accepted"].dtype == bool,
            "Wrong SCG projection",
        )
        tokens.append(r["token"])
        yield r
    need(fingerprint(tokens) == seal["group"], "Incomplete SCG handoff")


def check(z, row):
    alarm = sor.full_alarm(z)
    if "sweep" in row:
        sor_sweep.check(z, alarm, row["sweep"])
        return
    if "full" in row:
        sor_gates.check(z, alarm, row["full"], "full")
        return
    b = row["writeback"]
    sor_writeback.check(z, alarm, b)
    if "direct" in row:
        for name, d in row["direct"].items():
            sor_stage.validate(z, alarm, dict(d), name)
        need(
            np.array_equal(
                row["direct"]["O-FB"]["after_offsets"],
                b["all_after_offsets"],
                equal_nan=True,
            ),
            "Direct ITRC differs from all-write",
        )
    if "limb" in row:
        for name in ("limb", "retain"):
            alt = row[name]
            valid = b["available"]
            has = valid & b["used"][:, : 2 if name == "limb" else 3].any(axis=1)
            decision = (has & (b["ext"] > 0.18359375)) | (
                valid & ~has & (name == "limb")
            )
            mask = np.zeros_like(alarm)
            mask[alarm] = decision
            need(
                np.array_equal(alt["accepted"], mask)
                and np.array_equal(alt["decision"], decision)
                and np.array_equal(alt["has_evidence"], has)
                and np.array_equal(
                    alt["after_offsets"][~mask], z["raw"][~mask], equal_nan=True
                )
                and np.array_equal(
                    alt["after_offsets"][mask], b["candidate_xy"][decision]
                )
                and np.array_equal(alt["changed"], mask & b["all_changed"]),
                "Gate control mismatch",
            )


def ranking(folder, index, members, samples):
    order, budget = sor_topk.rank(members, [samples])
    sor_topk.confirm_order(order, budget)
    ranks = [{} for _ in members]
    for rank, (pos, i, *_) in enumerate(order, 1):
        ranks[pos][i] = rank
    writer = Writer(folder / "topk.bin")
    accepted = modified = full_changes = 0
    for pos, row in enumerate(rows(folder / "decisions.bin", index, len(members))):
        b = row["writeback"]
        raw = b["after_offsets"].copy()
        raw[tuple(b["idx"][:, 1:].T)] = b["observed_xy"]
        z = dict(raw=raw, observed=b["observed"], occupied=b["occupied"])
        top = sor_topk.write(z, b, ranks[pos], budget["K"])
        topk_checks.verify_result(z, b, top, ranks[pos], budget["K"])
        accepted += int(top["accepted"].sum())
        modified += int(top["changed"].sum())
        full_changes += int(b["changed"].sum())
        writer.add(dict(token=row["token"], topk=top))
    need(accepted == budget["K"] + budget["M"], "Different matched budget")
    return writer.seal(), dict(
        **budget, accepted=accepted, modified=modified, full_changes=full_changes
    )


def predict(root, split, c, d):
    from .formal_pad import iter_pad

    start = monotonic()
    key = pairs.version_key(c, d)
    meta = source(root, split, c, d)
    attempt = uuid4().hex
    folder = root / "runs" / split / key / attempt
    folder.mkdir(parents=True)
    pin = root / "pins" / split / (key + ".json")
    pin.parent.mkdir(parents=True, exist_ok=True)
    need(not pin.exists(), "Version already sealed")
    members, samples = [], []
    save(folder / "started.json", dict(time=now(), command=sys.argv, meta=meta))
    try:
        writer = Writer(folder / "decisions.bin")
        full = Writer(folder / "full.bin") if split == "test" else None
        for pos, item in enumerate(iter_pad(root.parent / "pad", split, c, d)):
            z = item["B"]
            need(
                z.keys() == sor.TRACE_KEYS
                and z["scheme"].item() == "B"
                and z["token"].item() == item["token"],
                "Expected full PAD",
            )
            m = dict(position=pos, token=item["token"])
            members.append(m)
            row = stages._produce(meta, item)
            check(z, row)
            writer.add(row)
            if full is not None:
                b = row["full"] if "full" in row else row["writeback"]
                need(b["scheme"].item() == "full", "Wrong projection")
                full.add(
                    dict(
                        token=m["token"],
                        xoff=b["after_offsets"],
                        accepted=b["accepted"],
                    )
                )
                if "writeback" in row:
                    samples.append(sor_topk.candidates(m, z, b))
        tokens = [m["token"] for m in members]
        need(len(tokens) == len(set(tokens)) == meta["members"], "Wrong group size")
        files = dict(decisions=writer.seal())
        budget = None
        if full is not None:
            files["full"] = full.seal()
        if samples:
            files["topk"], budget = ranking(
                folder, files["decisions"], members, samples
            )
        need(source(root, split, c, d) == meta, "SOR inputs changed")
        seal = folder / "seal.json"
        save(
            seal,
            dict(
                meta=meta,
                group=fingerprint(tokens),
                budget=budget,
                attempt=attempt,
                files=files,
                time=now(),
                seconds=monotonic() - start,
            ),
        )
        save(pin, dict(attempt=attempt, sha256=sha(seal)))
        print(now(), split, key, sha(pin), round(monotonic() - start, 2), flush=True)
    except BaseException as exc:
        save(
            folder / "failure.json",
            dict(time=now(), members=len(members), error=repr(exc)),
        )
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=["validation", "test"])
    p.add_argument("--wait", type=int, default=0)
    p.add_argument("--part", choices=["0", "1", "all"], default="all")
    args = p.parse_args()
    root = args.root.resolve()
    limit = monotonic() + args.wait
    remaining = [
        v
        for i, v in enumerate(versions(args.split))
        if args.part in ("all", str(i % 2))
    ]
    while remaining:
        for c, d in remaining:
            key = pairs.version_key(c, d) + ".json"
            if (root / "pins" / args.split / key).exists():
                checked(root, args.split, c, d)
            elif (root.parent / "pad" / "pins" / args.split / key).exists():
                predict(root, args.split, c, d)
            else:
                continue
            remaining.remove((c, d))
            break
        else:
            need(monotonic() < limit, f"Pending PAD seals: {remaining}")
            sleep(2)


if __name__ == "__main__":
    os.umask(0o077)
    main()
