"""只读核对 SOR 已登记预测。受控端另存打印的 index 指纹，评分时传回。"""

import argparse
import os
from pathlib import Path
from time import monotonic
import sys

import numpy as np

from utils.io import need, now, save, sha
from utils.readers.anatomy import COCO, torso_scales
from . import formal_sor as stage, formal_pairs as pairs, formal_pad as pad
from .inputs.build import fingerprint
from .pad_contract import ROOT, checked_json
from .preflight_sor_score import _sweep
from .scoring.sor_sweep import summary as summarize_sweep

REGISTERED = "380ad4e3d23403eab147729b16a5149cd408c07ac3622c90f6569f464739cfef"


def index(root, split):
    """首次登记对照执行日志中的独立发布凭据，不从待验副本重建指纹。"""
    logs = ["test0", "test1"] if split == "test" else ["validation"]
    pins = {}
    for log in logs:
        for line in (root / (log + ".log")).read_text().splitlines():
            stamp, origin, version, pin, elapsed = line.split()
            need(origin == split and version not in pins, "Wrong run or repeated group")
            pins[version] = pin
    expected = {pairs.version_key(c, d) for c, d in stage.versions(split)}
    need(set(pins) == expected, "Incomplete prediction coverage")
    target = root / (split + ".index.json")
    need(not target.exists(), "Keep original index")
    save(target, dict(split=split, pins=pins, registration=REGISTERED))
    print(sha(target), flush=True)


def verify(root, split, pin):
    """逐份验两层封存和有序条件。未核完不得读取任何评分资料。"""
    doc = checked_json(root / (split + ".index.json"), pin)
    reg = checked_json(root.parent / "registration.json", REGISTERED)
    protocol = checked_json(root.parent / "protocol.json", reg["protocol_sha256"])
    need(
        doc["split"] == split
        and doc["registration"] == REGISTERED
        and sha(root.parent / "pairs" / "pins" / (split + ".json")) == pad.PAIRS[split],
        "Wrong split",
    )
    groups = {}
    for c, d in stage.versions(split):
        key = pairs.version_key(c, d)
        checked_json(root / "pins" / split / (key + ".json"), doc["pins"][key])
        folder, seal = stage.checked(root, split, c, d)
        need(seal["meta"]["registration"] == REGISTERED, "Wrong protocol")
        required = {"decisions"}
        if split == "test":
            required.add("full")
            if seal["meta"]["source"] != "F07":
                required.add("topk")
        need(set(seal["files"]) == required, "Wrong scope")
        for role in required:
            path = folder / (role + ".bin")
            need(
                path.resolve() == path and sha(path) == seal["files"][role]["sha256"],
                "Unsealed " + role,
            )
        m = pad.manifest(root.parent / "pad", split, c, d)
        base, _ = pad._paths(root.parent / "pad", split, c, d)
        for i, ref in enumerate(m["batches"]):
            need(sha(base / f"{i:04d}.npy.z") == ref, "PAD files changed")
        if seal["meta"]["source"] != "F07":
            groups[(c, d)] = (
                folder,
                seal,
                None if d is None else protocol["seeds"][d - 1],
            )
    need(len(groups) == (10 if split == "validation" else 16), "Incomplete measurement")
    return groups


def joined(root, folder, seal, seed):
    meta = seal["meta"]
    split, c, d, n = [meta[k] for k in ("split", "condition", "draw", "members")]
    public = pad.iter_pad(root.parent / "pad", split, c, d)
    truth = pairs.iter_truth(root.parent / "pairs", split, c, d)
    stream = [
        stage.rows(folder / "decisions.bin", seal["files"]["decisions"], n),
        public,
        truth,
    ]
    if split == "test":
        stream.extend(
            stage.rows(folder / (role + ".bin"), seal["files"][role], n)
            for role in ("topk", "full")
        )
    tokens = []
    previous = None
    for pos, (row, item, ref, *extra) in enumerate(zip(*stream, strict=True)):
        z = item["B"]
        token = row["token"]
        need(
            item["token"] == token == ref["token"]
            and row["pad_sha256"] == pad.pad._pin(z),
            "SOR/PAD/source identity mismatch",
        )
        key = ref["video"], ref["anchor"]
        need(
            previous is None or previous < key, "Expected numeric video and frame order"
        )
        previous = key
        tokens.append(token)
        if extra:
            top, full = extra
            b = row["writeback"]
            need(
                top["token"] == full["token"] == token
                and np.array_equal(full["accepted"], b["accepted"])
                and np.array_equal(full["xoff"], b["after_offsets"], equal_nan=True),
                "Changed SCG handoff",
            )
            row.update(topk=top["topk"])
        off, miss = ref["offset"], ref["missing"]
        scales, _ = torso_scales(ref["reference"], ref["reference_observed"], COCO)
        need(
            np.array_equal(scales, ref["scale"], equal_nan=True)
            and not np.any(off & ~z["observed"])
            and not np.any(miss & ~ref["reference_observed"])
            and np.array_equal(
                z["observed"], ref["reference_observed"] & ~miss & ~z["nonfinite"]
            )
            and np.all(scales[np.nonzero(off)[1]] >= 5),
            "Ineligible truth",
        )
        info = dict(
            token=token,
            video=key[0],
            anchor=key[1],
            condition=c,
            draw=d,
            seed=seed,
            position=pos,
            group=seal["group"],
            pad_sha256=row["pad_sha256"],
        )
        yield info, z, ref, scales, row
    need(len(tokens) == n and fingerprint(tokens) == seal["group"], "Incomplete group")


def validation(root, groups, dest):
    results = []
    files = {}
    for (c, d), bundle in groups.items():
        key = pairs.version_key(c, d)
        path = dest / (key + ".bin")
        writer = stage.Writer(path)
        for info, z, truth, scales, row in joined(root, *bundle):
            s = row["sweep"]
            clip = _sweep(info, z, truth, scales, s)
            need(
                np.array_equal(
                    s["accepted"][-1][stage.sor.full_alarm(z)], s["available"]
                )
                and not np.any(s["accepted"][1:5] & ~s["accepted"][:4]),
                "Threshold nesting",
            )
            results.append(clip)
            writer.add(
                dict(
                    token=info["token"],
                    accepted=np.array(clip["accepted"]),
                    modified=np.array(clip["modified"]),
                    error_sum=np.array(clip["error_sum"]),
                    denominators=np.array([clip["untouched"], clip["offsets"]]),
                )
            )
        files[key] = writer.seal()
        print(now(), key, len(results), flush=True)
    report = summarize_sweep(results)
    need(len(report["rounds"]) == 10 and len(results) == 7730, "Incomplete A2")
    return {"2.3A2": report}, files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=["validation", "test"])
    p.add_argument("--index-sha256")
    p.add_argument("--dest")
    args = p.parse_args()
    root = args.root.resolve()
    if not args.index_sha256:
        return index(root, args.split)
    start = monotonic()
    groups = verify(root, args.split, args.index_sha256)
    print(now(), "verified", len(groups), flush=True)
    dest = root / "reports" / (args.dest or args.split)
    dest.mkdir(parents=True)
    scripts = [Path(__file__), ROOT / "utils/experiment/preflight_sor_score.py"]
    modules = (
        ["sor_sweep"]
        if args.split == "validation"
        else [
            "sor_gates",
            "sor_quality",
            "sor_ranking",
            "sor_offsets",
            "sor_expectation",
            "sor_selection",
            "sor_writeback",
        ]
    )
    scripts.extend(ROOT / f"utils/experiment/scoring/{m}.py" for m in modules)
    if args.split == "test":
        from .formal_sor_tables import evaluate

        scripts.append(ROOT / "utils/experiment/formal_sor_tables.py")
    else:
        evaluate = validation
    code = {str(f.relative_to(ROOT)): sha(f) for f in scripts}
    header = dict(
        mode="Formal",
        split=args.split,
        command=sys.argv,
        index_sha256=args.index_sha256,
        code=code,
        versions=len(groups),
        members=len(groups) * pairs.SIZES[args.split],
        registration=REGISTERED,
        start=now(),
    )
    save(dest / "start.json", header)
    try:
        tables, files = evaluate(root, groups, dest)
        need(
            {str(f.relative_to(ROOT)): sha(f) for f in scripts} == code,
            "Scorer changed",
        )
        save(dest / "tables.json", tables)
        receipt = dest / "receipt.json"
        save(
            receipt,
            dict(
                **header,
                files=files,
                finished=now(),
                seconds=monotonic() - start,
                tables_sha256=sha(dest / "tables.json"),
            ),
        )
        print(now(), receipt, sha(receipt), flush=True)
    except BaseException as exc:
        save(dest / "failure.json", dict(**header, error=repr(exc), time=now()))
        raise


if __name__ == "__main__":
    os.umask(0o077)
    main()
