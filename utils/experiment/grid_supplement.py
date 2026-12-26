"""按 1L 补测清单从公开输入重建四路特征，逐片段核对原有方案，再封存新增预测。"""

import gzip
import json
from hashlib import sha256
from pathlib import Path
import sys
import os

import numpy as np
from atsr import pipeline
from utils.io import bits, need, read, sha, now
from .grid_entry import HERE, P5, publish, scope, setup
from .grid_select import DEST, locked
from .pad_contract import checked_json
from . import formal_pairs as pairs, formal_pad, formal_transfer as transfer
from . import preflight_feature_numpy as features
from .preflight_recognition_inputs import _adjacent_gate
from .predict import ofmr, sor_stage, sor_writeback
from .predict.sor import full_alarm

SPEC = HERE / "supplement.json"
CONF = read(SPEC)
N = CONF["clips"]
FULL = "AT-SR"
NAIVE = "Naive-Rep"
ITRC = "w/o ITRC"
SCG = "w/o SCG"
OFMR = "w/o OFMR"
EXTRA = CONF["methods"]
KEYS = [(c, d) for c in EXTRA for d in CONF["draws"]]
JOBS = [(c, d, m) for c, d in KEYS for m in EXTRA[c]]
need(
    len(JOBS) == len(set(JOBS)) == 21
    and N == 1337
    and CONF["split"] == "test"
    and not CONF["rerank"],
    "Wrong supplement",
)


def base(x, k):
    out, a, t = scope(k)
    need(locked(out) == CONF["selection"], "Changed selection")
    checked_json(x / "pairs/pins/test.json", formal_pad.PAIRS["test"])
    checked_json(x / "p5-audit.json", P5)
    saved = DEST / out.name
    check = read(saved / "review.json")
    need(
        check["selection"] == CONF["selection"]
        and check["tau"] == t
        and check["bp"] == k,
        "Unverified source",
    )
    meta = checked_json(
        saved / "stages/features.json", check["verified_files"]["stages/features.json"]
    )
    idx = checked_json(
        out / "network-input/index.json", meta["files"]["network-input/index.json"]
    )
    need(
        not ({f"{m}:{c}:{d}" for c, d, m in JOBS} & set(idx["allocation"]["all"])),
        "Existing Formal version reused as new data",
    )
    return out, a, t, idx


def pack(obs, tau, methods, trace):
    raw, valid, occ, ball = (
        obs["xy"],
        obs["observed"],
        obs["occupied"],
        obs["ball"][10:30],
    )
    need(
        trace["window"] == bits(raw)
        and trace["observed"] == bits(valid)
        and trace["ball"] == bits(ball)
        and np.array_equal(obs["frames"], obs["ball_frames"][10:30]),
        "Changed public data",
    )
    q = pipeline.repair_window(raw, observed=valid, occupied=occ)
    p = q.pad
    need(
        p.parameters.profile == "PAD-G"
        and p.parameters.threshold == tau
        and np.array_equal(p.alarm, p.peak & (p.score > tau)),
        "Alarm condition",
    )
    z = vars(p)
    alarm = full_alarm(z)
    arrays = {}

    def add(name, xoff, xy, post, remain):
        data = features.build_features(xy, post, remain, occ, ball)[1]
        arr = np.asarray(data, dtype=np.float32, order="C")
        need(arr.shape == features.SHAPE and np.isfinite(arr).all(), "Invalid feature")
        if name in trace["methods"]:
            row = trace["methods"][name]
            need(
                (row["xoff"], row["final"], row["fp64"], row["features"])
                == (bits(xoff), bits(xy), bits(data), bits(arr)),
                f"Feature mismatch {name}",
            )
        arrays[name] = arr

    add(FULL, q.after_offsets, q.coordinates, q.post_valid, q.M_remain)

    def recover(name, xoff, take, mode):
        rec = ofmr.recover(z, xoff, take, mode)
        add(name, xoff, rec["coordinates"], rec["post_valid"], rec["M_remain"])

    if NAIVE in methods or ITRC in methods:
        direct = sor_stage.compute(z, alarm, "O0")
        if NAIVE in methods:
            recover(NAIVE, direct["after_offsets"], direct["accepted"], "M-A")
        if ITRC in methods:
            adj = _adjacent_gate(z, alarm)
            for f in (
                "idx",
                "source",
                "available",
                "candidate_xy",
                "ref_frames",
                "ref_xy",
            ):
                need(
                    np.array_equal(adj[f], direct[f], equal_nan=True),
                    "O0 candidate mismatch " + f,
                )
            recover(ITRC, adj["after_offsets"], adj["accepted"], "M-B")
    if SCG in methods:
        scg = sor_writeback.compute(z, alarm, "O-FB")
        need(
            np.array_equal(scg["after_offsets"], q.after_offsets)
            and np.array_equal(scg["accepted"], q.offset_accepted),
            "SCG mismatch",
        )
        recover(SCG, scg["all_after_offsets"], scg["all_accepted"], "M-B")
    if OFMR in methods:
        recover(OFMR, q.after_offsets, q.offset_accepted, "M-A")
    return arrays


def versions(x, out, idx, c, d, tau, limit=None):
    key = pairs.version_key(c, d)
    root = out / "network-input" / key
    ref = checked_json(root / "seal.json", idx["pins"][key])
    need(
        ref["key"] == key
        and ref["protocol"] == idx["protocol"]
        and ref["trace"] == sha(root / "trace.jsonl.gz")
        and len(set(ref["tokens"])) == N,
        "Source trace drift",
    )
    methods = set(EXTRA["C7"] if c == "C5" else EXTRA[c])
    if c == "C4":
        methods.add(SCG)
    stream = pairs.iter_public(x / "pairs", "test", c, d)
    with gzip.open(root / "trace.jsonl.gz", "rt") as tr:
        for i, (obs, token, line) in enumerate(
            zip(stream, ref["tokens"], tr, strict=True)
        ):
            trace = json.loads(line)
            need(trace["token"] == obs["token"] == token, "Different clip order")
            if c in ("C4", "C5"):
                need(
                    ({SCG, FULL} if c == "C4" else methods | {FULL})
                    <= set(trace["methods"]),
                    "Missing control",
                )
            yield token, pack(obs, tau, methods, trace)
            if limit and i + 1 >= limit:
                return


def predict_group(x, out, idx, c, d, tau, net):
    from . import formal_predict as predict
    import torch

    new = EXTRA.get(c, [])
    group = {m: np.empty((N, *features.SHAPE), np.float32) for m in new}
    tokens = []
    hashes = {}
    for i, (token, arrays) in enumerate(versions(x, out, idx, c, d, tau)):
        tokens.append(token)
        for m, a in arrays.items():
            hashes.setdefault(m, sha256()).update(a)
            if m in group:
                group[m][i] = a
    need(len(tokens) == len(set(tokens)) == N, "Missing clip")
    key = pairs.version_key(c, d)
    ref = checked_json(out / "network-input" / key / "seal.json", idx["pins"][key])
    ids = {m: h.hexdigest() for m, h in hashes.items()}
    for m in set(ids) - set(group):
        need(ids[m] == ref["methods"][f"{m}:{c}:{d}"]["sha256"], "Control drift " + m)
    outputs = {}
    for m, data in group.items():
        samples = [bits(a) for a in data]
        batches = [
            bits(predict.pad(torch.from_numpy(data[i : i + 16])).numpy())
            for i in range(0, N, 16)
        ]
        with predict.only(x / "pairs/test/public.json"):
            outputs[m] = predict.run(net, tokens, torch.from_numpy(data))
        need(
            samples == outputs[m]["inputs"]
            and batches == outputs[m]["physical_input"]
            and sha256(data).hexdigest() == ids[m],
            "Input changed during inference",
        )
    return dict(
        group=key,
        tau=tau,
        code=sha(__file__),
        features=ids,
        controls=sorted(set(ids) - set(group)),
        parent=idx["pins"][key],
        predictions=outputs,
    )


def validate(doc, out, idx, c, d, t):
    key = pairs.version_key(c, d)
    need(
        doc["parent"] == idx["pins"][key]
        and doc["tau"] == t
        and doc["code"] == sha(__file__)
        and doc["group"] == key
        and set(doc["predictions"]) == set(EXTRA.get(c, [])),
        "Supplement drift",
    )
    origin = checked_json(out / "network-input" / key / "seal.json", doc["parent"])
    for m in doc["controls"]:
        need(
            doc["features"][m] == origin["methods"][f"{m}:{c}:{d}"]["sha256"],
            "Control identity",
        )
    for p in doc["predictions"].values():
        scores = np.asarray([r["scores"] for r in p["rows"]])
        need(
            scores.shape == (N, 8)
            and np.isfinite(scores).all()
            and len(p["physical_input"]) == 84
            and [r["member"] for r in p["rows"]] == origin["tokens"]
            and [r["prediction"] for r in p["rows"]] == scores.argmax(1).tolist()
            and len(p["inputs"]) == N,
            "Invalid predictions",
        )


def run(x, k, probe=False):
    out, a, t, idx = base(x, k)
    setup(t, a)
    checks = [("C5", 1), *KEYS]
    if probe:
        for c, d in checks:
            need(len(list(versions(x, out, idx, c, d, t, 3))) == 3, "Probe")
        print("probe OK", k)
        return
    from . import formal_predict as predict

    os.umask(0o077)
    device = predict.settings()
    audit = checked_json(x / "p5-audit.json", P5)
    net, stamp = predict.restore(
        x / "t4" / transfer.REAL / "inference",
        audit["identity_sha256"],
        audit["model_state"],
    )
    need(
        audit["epoch"] == 41
        and audit["model_sha256"] == read(DEST / out.name / "review.json")["model"],
        "Model drift",
    )
    pins = {}
    folder = out / "supplement"
    for c, d in checks:
        key = pairs.version_key(c, d)
        path = folder / (key + ".json")
        if not path.exists():
            doc = predict_group(x, out, idx, c, d, t, net)
            validate(doc, out, idx, c, d, t)
            publish(path, doc)
            path.chmod(0o400)
        validate(read(path), out, idx, c, d, t)
        pins[key] = sha(path)
        print(now(), k, key, "checked", flush=True)
    need(predict.snapshot(net) == stamp, "Model mutation")
    seal = dict(
        bp=k,
        tau=t,
        model=audit["model_sha256"],
        epoch=41,
        device=device,
        selection=locked(out),
        spec=sha(SPEC),
        code=sha(__file__),
        pairs=formal_pad.PAIRS["test"],
        pins=pins,
    )
    publish(folder / "seal.json", seal)
    print(now(), "supplement sealed", k, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), int(sys.argv[2]), "--probe" in sys.argv)
