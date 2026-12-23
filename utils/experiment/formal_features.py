"""从独立封存的可观测输入与上游输出构建 4.4 和 4.5 的实际含球输入。"""

import argparse
import gzip
import json
import os
from pathlib import Path
from itertools import repeat
from uuid import uuid4
import numpy as np
from filelock import FileLock
from atsr.pipeline import repair_window, recognition_features
from utils.io import sha, bits, save, read, need, now
from . import formal_pairs as pairs, formal_pad as pad, formal_sor as sor
from . import formal_recover as recover, formal_sor_adjacent as adj
from . import preflight_feature_numpy as fv
from .preflight_recognition_inputs import matrix
from .predict import sor_stage, ofmr
from .predict.sor import full_alarm
from .inputs.build import fingerprint
from .pad_contract import checked_json, ROOT

FREEZE = "922c1c7e146bafc41f81971c21f37d0d47e60fdfb276a4b624980671a4009eab"
N = 1337
EPS = 1.0e-6
FULL = "AT-SR"


def plan(x):
    reg = checked_json(x / "analysis-freeze.json", FREEZE)
    data = reg["matrix"]
    need(
        fingerprint(data) == fingerprint(matrix()) and len(data["all"]) == 99,
        "Different allocation",
    )
    out = {}
    for k, (m, c, d) in data["all"].items():
        out.setdefault(pairs.version_key(c, d), {})[m] = k
    need(
        len(out) == 28 and all(FULL in v for v in out.values()),
        "Wrong recognition groups",
    )
    return data, out


def implementation():
    files = [
        "atsr/pipeline.py",
        "atsr/resources/volleyball/atsr_1.0.0.yaml",
        "models/mpgcn/dataset/atsr_feeders/volleyball.py",
        "utils/experiment/preflight_feature_numpy.py",
        "utils/experiment/predict/ofmr.py",
        "utils/experiment/predict/sor_stage.py",
        "utils/experiment/formal_features.py",
        "utils/experiment/formal_pairs.py",
        "utils/experiment/formal_pad.py",
        "utils/experiment/formal_sor.py",
        "utils/experiment/formal_sor_adjacent.py",
        "utils/experiment/formal_recover.py",
        "uv.lock",
    ]
    return {p: sha(ROOT / p) for p in files}


def held(x, c, d):
    pins = checked_json(x / "analysis-freeze.json", FREEZE)["pins"]
    key = pairs.version_key(c, d)

    def control(n):
        return checked_json(x / n, pins[n])

    out = {"pairs": pins["pairs/pins/test.json"]}
    control("pairs/pins/test.json")
    out["pad"] = control("pad/test-seal.json")["versions"][key]["pin"]
    need(
        read(x / "pad/pins/test" / f"{key}.json")["sha256"] == out["pad"],
        "PAD version drift",
    )
    if c != "C13":
        out["sor"] = control("sor/test.index.json")["pins"][key]
        need(
            sha(x / "sor/pins/test" / f"{key}.json") == out["sor"], "SOR version drift"
        )
    if (c, d) in recover.MATRIX:
        out["recovery"] = control("recover/sealed.json")["versions"][key]
        need(
            sha(x / "recover/pins" / f"{key}.json") == out["recovery"],
            "P4 version drift",
        )
    if c in ("C5", "C6"):
        out["adjacent"] = read(x / "sor/adjacent" / key / "pin.json")["sha256"]
    return out


def streams(x, c, d):
    sources = [
        pairs.iter_public(x / "pairs", "test", c, d),
        pad.iter_pad(x / "pad", "test", c, d),
    ]

    def empty():
        return repeat(None, N)

    if c == "C13":
        sources.append(empty())
    else:
        path, seal = sor.checked(x / "sor", "test", c, d)
        sources.append(sor.rows(path / "decisions.bin", seal["files"]["decisions"], N))
    sources.append(
        recover.iter_recovered(x / "recover", c, d)
        if (c, d) in recover.MATRIX
        else empty()
    )
    sources.append(
        adj.iter_adjacent(x / "sor", "test", c, d) if c in ("C5", "C6") else empty()
    )
    return zip(*sources, strict=True)


def delta(a, b):
    return np.linalg.norm(a - b, axis=-1) > EPS


def aligned(obs, r, w, recovery, adjacent):
    z = r["B"]
    token = obs["token"]
    need(
        all(v is None or v["token"] == token for v in (r, w, recovery, adjacent))
        and all(
            np.array_equal(obs[a], z[b])
            for a, b in [
                ("persons", "persons"),
                ("frames", "source_frames"),
                ("xy", "raw"),
                ("observed", "observed"),
                ("occupied", "occupied"),
            ]
        )
        and np.array_equal(r["ball"], obs["ball"])
        and np.array_equal(obs["ball_frames"][10:30], obs["frames"]),
        "Unmatched identity or frame",
    )
    if w is not None:
        need(
            w["pad_sha256"] == pad.pad._pin(z)
            and (adjacent is None or adjacent["pad_sha256"] == w["pad_sha256"]),
            "Misbound decision",
        )
    return z


def render(methods, obs, r, w, rv, adjacent):
    z = aligned(obs, r, w, rv, adjacent)
    raw, valid, occ, ball = z["raw"], z["observed"], z["occupied"], obs["ball"][10:30]
    alarm = full_alarm(z)
    detail = {
        "token": obs["token"],
        "window": bits(raw),
        "observed": bits(valid),
        "ball": bits(ball),
        "methods": {},
    }
    values = {}

    def record(m, a, xoff=raw, final=raw, accepted=None, writing=None):
        f = np.asarray(a, dtype=np.float32, order="C")
        need(
            f.shape == fv.SHAPE and np.isfinite(f).all() and m not in values,
            "Invalid model input",
        )
        values[m] = f
        detail["methods"][m] = dict(
            features=bits(f),
            fp64=bits(a),
            xoff=bits(xoff),
            final=bits(final),
            accepted=0 if accepted is None else int(accepted.sum()),
            moved=int((valid & delta(xoff, raw)).sum()),
            filled=0 if writing is None else int(writing.sum()),
        )

    for m in ("Clean-Ref", "Unrepaired"):
        if m in methods:
            record(m, fv.reference(raw, valid, ball))
    if "Mask-Only" in methods:
        record(
            "Mask-Only",
            fv.build_features(raw, valid, z["explicit_missing"], occ, ball)[1],
        )
    q = repair_window(raw, observed=valid, occupied=occ)
    need(np.array_equal(q.pad.alarm, alarm[q.pad.frames]), "Full PAD differs")
    if w is None:
        scg = sor.stages.full_window(z)
    else:
        scg = w.get("writeback", w.get("full"))
    need(
        np.array_equal(q.after_offsets, scg["after_offsets"])
        and np.array_equal(q.offset_accepted, scg["accepted"]),
        "Full SOR differs",
    )
    xoff = q.after_offsets
    pre, post = fv.build_features(q.coordinates, q.post_valid, q.M_remain, occ, ball)
    need(np.array_equal(post, recognition_features(q, ball)), "MP-GCN adapter differs")
    record(FULL, post, xoff, q.coordinates, q.offset_accepted, q.missing_recovered)
    if rv is not None:
        for field, arr in [
            ("xoff", xoff),
            ("accepted", q.offset_accepted),
            ("B", q.coordinates),
            ("post_valid", q.post_valid),
            ("remaining", q.M_remain),
            ("write", q.missing_recovered),
        ]:
            need(np.array_equal(rv[field], arr), f"P4 output differs {field}")
        for i, a in enumerate([pre, post]):
            need(
                [bits(a), bits(a.astype(np.float32))]
                == rv["feature_hashes"][i].tolist(),
                "P4 inputs differ",
            )
    if "w/o RMFM" in methods:
        record(
            "w/o RMFM", pre, xoff, q.coordinates, q.offset_accepted, q.missing_recovered
        )

    def recover_m(m, source, take, which):
        b = ofmr.recover(z, source, take, which)
        built = fv.build_features(
            b["coordinates"], b["post_valid"], b["M_remain"], occ, ball
        )[1]
        record(m, built, source, b["coordinates"], take, b["write"])
        return b

    if "w/o OFMR" in methods:
        b = recover_m("w/o OFMR", xoff, scg["accepted"], "M-A")
        need(
            np.array_equal(b["coordinates"], rv["A"])
            and np.array_equal(b["write"], rv["write"])
            and detail["methods"]["w/o OFMR"]["features"] == rv["feature_hashes"][2, 1],
            "P4 M-A differs",
        )
        detail["methods"]["w/o OFMR"]["local"] = np.flatnonzero(
            b["write"] & delta(rv["A"], rv["B"])
        ).tolist()
    if "w/o SCG" in methods:
        a = scg["all_after_offsets"]
        recover_m("w/o SCG", a, scg["all_accepted"], "M-B")
        detail["methods"]["w/o SCG"]["local"] = np.flatnonzero(delta(a, xoff)).tolist()
    if "w/o ITRC" in methods:
        need(np.array_equal(scg["idx"], adjacent["idx"]), "Candidate targets differ")
        have = scg["available"] & adjacent["available"]
        diff = scg["available"] ^ adjacent["available"]
        diff[have] = delta(scg["candidate_xy"][have], adjacent["candidate_xy"][have])
        recover_m("w/o ITRC", adjacent["after_offsets"], adjacent["accepted"], "M-B")
        detail["methods"]["w/o ITRC"]["local"] = scg["idx"][diff, 1:].tolist()
    if "Miss-Only" in methods:
        recover_m("Miss-Only", raw, np.zeros_like(valid), "M-A")
    if "Naive-Rep" in methods:
        o = sor_stage.compute(z, alarm, "O0")
        if "direct" in w:
            need(
                np.array_equal(o["after_offsets"], w["direct"]["O0"]["after_offsets"]),
                "O0 differs",
            )
        recover_m("Naive-Rep", o["after_offsets"], o["accepted"], "M-A")
    need(set(values) == set(methods), "Missing recognition method")
    for m, a in values.items():
        d = detail["methods"][m]
        if m == FULL:
            continue
        diff = np.abs(a.astype(float) - values[FULL].astype(float))
        d.update(
            changed=int((diff > EPS).sum()),
            maxdiff=float(diff.max()),
            different=bool(np.any(diff)),
        )
        if m == "w/o RMFM":
            d["local_count"] = d["changed"]
    return values, detail


def pack(x, key, check=False):
    matrix_all, groups = plan(x)
    methods = groups[key]
    _, c, d = matrix_all["all"][methods[FULL]]
    pins = held(x, c, d)
    if check:
        return render(methods, *next(streams(x, c, d)))[1]["token"]
    dest = x / "network-input"
    dest.mkdir(exist_ok=True)
    with FileLock(dest / (key + ".lock"), timeout=0):
        path = dest / key
        pin = dest / (key + ".sha256")
        if pin.exists():
            return verify(x, key, pin.read_text().strip())
        need(not path.exists(), "Unpinned package remains; review before resume")
        stage = dest / (key + "-" + uuid4().hex)
        stage.mkdir()
        start = now()
        code = implementation()
        handles = {
            m: (stage / (fingerprint(name) + ".raw")).open("xb")
            for m, name in methods.items()
        }
        tokens = []
        try:
            with gzip.open(stage / "trace.jsonl.gz", "xt", compresslevel=1) as fp:
                for rows in streams(x, c, d):
                    arrays, meta = render(methods, *rows)
                    tokens.append(meta["token"])
                    fp.write(
                        json.dumps(
                            meta, sort_keys=True, allow_nan=False, separators=(",", ":")
                        )
                        + "\n"
                    )
                    for m, a in arrays.items():
                        handles[m].write(a.tobytes())
        finally:
            for f in handles.values():
                f.close()
        need(
            len(tokens) == len(set(tokens)) == N
            and pins == held(x, c, d)
            and code == implementation(),
            "Invalid source",
        )
        outputs = {}
        for m, k in methods.items():
            data = stage / (fingerprint(k) + ".raw")
            need(data.stat().st_size == N * np.prod(fv.SHAPE) * 4, "Truncated features")
            outputs[k] = dict(file=data.name, sha256=sha(data))
        save(
            stage / "seal.json",
            dict(
                protocol=FREEZE,
                code=code,
                start=start,
                time=now(),
                parents=pins,
                key=key,
                tokens=tokens,
                trace=sha(stage / "trace.jsonl.gz"),
                methods=outputs,
            ),
        )
        h = sha(stage / "seal.json")
        stage.rename(path)
        pin.write_text(h + "\n")
        print(now(), key, h, len(methods), flush=True)
        return h


def verify(x, key, pin):
    p = x / "network-input" / key
    z = checked_json(p / "seal.json", pin)
    need(
        z["key"] == key
        and z["protocol"] == FREEZE
        and z["code"] == implementation()
        and sha(p / "trace.jsonl.gz") == z["trace"]
        and len(z["tokens"]) == len(set(z["tokens"])) == N,
        "Broken feature trace",
    )
    for k, m in z["methods"].items():
        need(
            m["file"] == fingerprint(k) + ".raw" and sha(p / m["file"]) == m["sha256"],
            "Broken member",
        )
    _, c, d = plan(x)[0]["all"][next(iter(z["methods"]))]
    need(z["parents"] == held(x, c, d), "Stale upstream")
    return pin


def main():
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser()
    parser.add_argument("x", type=Path)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    x = args.x.resolve()
    m, groups = plan(x)
    os.umask(0o077)
    if args.probe:
        for key in groups:
            print(key, pack(x, key, True)[:10])
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pins = dict(zip(groups, pool.map(pack, [x] * len(groups), groups), strict=True))
    target = x / "network-input/index.json"
    if target.exists():
        need(read(target)["pins"] == pins, "Different index")
        return
    save(
        target,
        dict(
            protocol=FREEZE,
            time=now(),
            allocation=m,
            pins=pins,
            count=N * len(m["all"]),
        ),
    )
    print("NETWORK INPUT", sha(target), flush=True)


if __name__ == "__main__":
    main()
