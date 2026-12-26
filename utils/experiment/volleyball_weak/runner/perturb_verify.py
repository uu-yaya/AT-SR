"""无标签 WS-41 验证。逐轮回放 WS-3/WS-6，七档共用落点，10 帧单独配对。"""

from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import platform

import numpy as np

from utils.experiment.inputs import manifests, directions
from utils.io import bits, need, read, save, sha, verify_files, now
from ..archive import ROOT, EXPERIMENT
from ..roster import roster
from . import perturb as p

RUN = "ws-pairing-20261227"
WORK = EXPERIMENT / "workdir" / RUN
OUT = EXPERIMENT / "results" / RUN
BASE = EXPERIMENT / "workdir/ws-validation-20261226"
PREV = EXPERIMENT / "workdir/ws-recovery-20261227"
WS3 = EXPERIMENT / "results/ws-validation-20261226/receipts/inputs.json"
WS6 = EXPERIMENT / "results/ws-recovery-20261227/inputs.json"
PREVIOUS = ("ws_p999", "position_uniform", "fs_p999")
AMPLITUDES = {
    "C3": 1,
    "C4": 2,
    "C5": 2,
    "C6": 2,
    "C7": 1,
    "C8": 0.5,
    "C9": 0.75,
    "C10": 1.25,
    "C11": 1.5,
    "C12": 1.75,
    "C13": 2,
    "WS-FS": 2,
    "WS-S2": 2,
}


def sources():
    files = [
        Path(__file__).resolve(),
        Path(p.__file__),
        WS3,
        WS6,
        p.POLICY,
        ROOT / "utils/experiment/nba/perturb.py",
        ROOT / "utils/readers/anatomy.py",
        ROOT / "utils/io.py",
        ROOT / "utils/experiment/volleyball_weak/roster.py",
        ROOT / "utils/readers/volleyball_clips.json",
        *(ROOT / "utils/experiment/inputs").glob("*.py"),
    ]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def rows(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def index():
    need(
        sha(BASE / "inputs.json")
        == sha(WS3)
        == "c1657fda7a841d069b703bfcb7b6aaf6f50e667d727df67808d7afbc7c639036"
        and sha(WS6)
        == "6d0c23addcd3bd28d1119b55295ef7811ffecf6f00c9dee1cce8f6ac4b21b4b0",
        "Changed WS-3/6 receipts",
    )
    verify_files(BASE, read(WS3)["files"])
    prior = read(WS6)
    cfg = read(BASE / "protocol.json")
    need(
        cfg["schema"] == p.PROTOCOL
        and cfg["domain"] == p.DATA
        and cfg["split"] == "validation"
        and not cfg["use_labels"]
        and not cfg["test"]
        and not cfg["formal"]
        and tuple(cfg["seeds"]) == p.SEEDS == tuple(prior["seeds"])
        and cfg["numpy"] == np.__version__ == prior["numpy"]
        and cfg["sampling_sha256"] == sha(p.POLICY) == p.POLICY_SHA
        and sha(PREV / "inputs.csv") == prior["index"]
        and prior["split"] == "validation"
        and not prior["labels"]
        and not prior["test"],
        "Invalid validation domain",
    )
    names = roster()["validation"]
    need(
        len(names) == len(set(names)) == 773
        and len({n.split("-")[0] for n in names}) == 8,
        "Validation roster",
    )
    idx = list(
        zip(
            names,
            rows(BASE / "public.csv"),
            rows(BASE / "private.csv"),
            rows(PREV / "inputs.csv"),
            strict=True,
        )
    )
    return idx, cfg["versions"], prior["versions"]


def check_regions(plan, label, duration):
    areas = plan.regions[label]
    rebuilt = np.zeros_like(plan.observed)
    slots = np.flatnonzero(plan.occupied)
    need(
        len(areas) == len(slots) == len(np.unique(areas[:, :2], axis=0)),
        "Repeated region",
    )
    for m, part, start in areas:
        need(
            m in slots and 0 <= part < 5 and 0 <= start <= 41 - duration,
            "Invalid window",
        )
        rebuilt[start : start + duration, m, manifests.PART_JOINTS[part]] = True
    need(
        np.array_equal(rebuilt & plan.observed, plan.masks[label]),
        "Unexpected raw missing",
    )


def check_arm(plan, arm, old, original, versions):
    off = plan.offsets(arm)
    expected = (int(plan.eligible.sum()) + 10) // 20
    t, m, j = off.index
    pool = plan.eligible & ~(
        plan.masks["rand"] | plan.masks["long" if arm == "long" else "part"]
    )
    picked = np.zeros_like(pool)
    picked[t, m, j] = True
    need(
        pool[t, m, j].all()
        and len(t) == expected == picked.sum()
        and not (picked[1:] & picked[:-1]).any()
        and off.pool["size"] == pool.sum()
        and off.pool["members"]["sha256"] == bits(pool.transpose(1, 2, 0))
        and off.conditional.shape == (expected,)
        and ((off.conditional > 0) & (off.conditional <= 1)).all()
        and (plan.scale[m] >= 5).all(),
        "Offset selection mismatch",
    )
    uv = np.array([(math.cos(a), math.sin(a)) for a in off.angles]).reshape(-1, 2)
    need(np.array_equal(off.unit, uv), "Invalid angle")
    d = plan.key["draw"]
    if arm in PREVIOUS:
        prefix = f"{arm}_{d}_"
        for label, values in (
            ("points", off.points),
            ("unit", off.unit),
            ("angle", off.angles),
            ("prob", off.conditional),
        ):
            need(
                np.array_equal(values, old[prefix + label]),
                "Changed WS-3 " + prefix + label,
            )
        need(
            json.loads(str(old[prefix + "retries"])) == off.retries,
            "Changed direction retries",
        )
        for k, c in ((1, "C3"), (2, "C4")):
            pos = versions.index([arm, c, d])
            xy = plan.xy.copy()
            xy[t, m, j] += k * plan.scale[m, None] * uv
            need(
                np.array_equal(xy, original[pos])
                and np.array_equal(picked[2:-2], old["truth"][pos]),
                "Changed WS-3 paired coordinates",
            )
    return picked


def check_conditions(plan, old, original, versions, whole, record, ledger):
    d = plan.key["draw"]
    for k, obj in (
        ("rand", plan.masks["rand"]),
        ("part", plan.masks["part"]),
        ("zones", plan.regions["part"]),
    ):
        need(np.array_equal(old[k + str(d)], obj), "Changed WS-3 " + k)
    need(
        np.array_equal(old["scale"], plan.scale)
        and np.array_equal(old["domain"], plan.observed[2:-2]),
        "Invalid clean sample",
    )
    check_regions(plan, "part", 5)
    check_regions(plan, "long", 10)
    mask, meta = plan.whole
    need(
        record == meta
        and np.array_equal(plan.occupied, (whole != 0).any((0, 2, 3)))
        and not (mask.any(0) & (whole != 0).any((0, 3))).any(),
        "Changed C14 draw",
    )
    picked = {arm: check_arm(plan, arm, old, original, versions) for arm in p.SUFFIX}
    rand, part, long = (plan.masks[k] for k in ("rand", "part", "long"))
    missing = {
        "C1": rand,
        "C2": part,
        "C5": rand,
        "C6": part,
        "C7": rand,
        "C14": mask,
        "WS-S1": long,
        "WS-S2": long,
    }
    alternate = {"C13": "position_uniform", "WS-FS": "fs_p999", "WS-S2": "long"}
    zero = np.zeros_like(plan.observed)
    pack = {}
    for c in p.CONDITIONS:
        x = plan.observable(c)
        miss = missing.get(c, zero)
        changed = zero
        target = plan.xy.copy()
        if c in AMPLITUDES:
            arm = alternate.get(c, "ws_p999")
            off = plan.offsets(arm)
            changed = picked[arm]
            t, m, j = off.index
            target[t, m, j] += AMPLITUDES[c] * plan.scale[m, None] * off.unit
            near = target[t, m, j]
            for point in near[(np.abs(near) < 1).all(axis=1)]:
                need(not directions.protected(point), "Invalid landing")
        target[miss] = 0
        need(
            x.dtype == np.float64
            and x.shape == (41, 12, 17, 2)
            and np.array_equal(x, target)
            and not (changed & miss).any()
            and not (miss & ~plan.observed).any()
            and np.array_equal((x != plan.xy).any(-1), changed | miss)
            and np.array_equal((x != 0).any(-1), plan.observed & ~miss),
            "Observable mismatch: " + c,
        )
        if c == "C14":
            need(np.array_equal(x, whole), "C14 changed")
        if c in ("C13", "WS-FS"):
            need(
                np.array_equal(x, original[versions.index([alternate[c], "C4", d])]),
                "WS-3 special input",
            )
        if c in ("C1", "C2", "C3", "C4", "C5", "C6", "C7"):
            pack[int(c[1:]), d] = x
        ledger.append(
            dict(
                sample_id=plan.name,
                draw=d,
                condition=c,
                missing=int(miss.sum()),
                offsets=int(changed.sum()),
                xy=bits(x),
            )
        )
    return pack, dict(
        sample_id=plan.name,
        draw=d,
        seed=plan.seed,
        planned=plan.plan["N"],
        rand=int(rand.sum()),
        part=int(part.sum()),
        long=int(long.sum()),
        long_regions=bits(plan.regions["long"]),
        long_mask=bits(long),
        long_points=bits(plan.offsets("long").points),
        long_unit=bits(plan.offsets("long").unit),
        c14=int(mask.sum()),
        c14_retries=meta["retries"],
        order_retries=sum(len(o.rejected_orders) for o in map(plan.offsets, p.SUFFIX)),
        direction_retries=sum(len(o.retries) for o in map(plan.offsets, p.SUFFIX)),
    )


def one(i, entry, versions, before):
    sid, a, b, c = entry
    common = BASE / f"public/{i:04d}.npy"
    ref = BASE / f"truth/{i:04d}.npz"
    prior = PREV / f"public/{i:04d}.npz"
    logs = PREV / f"private/{i:04d}.json"
    need(
        sid == b["sample_id"]
        and i == int(a["index"]) == int(b["index"]) == int(c["index"])
        and all(
            sha(f) == expected
            for f, expected in (
                (common, a["sha256"]),
                (ref, b["sha256"]),
                (prior, c["public"]),
                (logs, c["private"]),
            )
        ),
        "Wrong upstream version",
    )
    original = np.load(common, mmap_mode="r", allow_pickle=False)
    clean = p.prepare(
        original[0], split="validation", sample_id=sid, draw=0
    ).observable("C0")
    need(bits(clean) == b["xy_sha256"], "Changed clean input")
    pack = {(0, 0): clean}
    ledger = [
        dict(
            sample_id=sid, draw=0, condition="C0", missing=0, offsets=0, xy=bits(clean)
        )
    ]
    pairs = []
    with np.load(ref, allow_pickle=False) as f, np.load(prior, allow_pickle=False) as w:
        old = dict(f)
        whole = w["xy"]
        records = read(logs)
        need(bits(w["ball"]) == b["ball_sha256"], "Wrong ball")
        for draw in (1, 2, 3):
            plan = p.prepare(clean, split="validation", sample_id=sid, draw=draw)
            values, stats = check_conditions(
                plan,
                old,
                original,
                versions,
                whole[draw - 1],
                records[draw - 1],
                ledger,
            )
            pack.update(values)
            pairs.append(stats)
    need(
        bits(np.stack([pack[a, d] for a, d in before if a != 14])) == c["xy"],
        "Changed C0-C7",
    )
    return ledger, pairs


def table(path, data):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=data[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    raw = out.getvalue().encode()
    if path.exists():
        need(path.read_bytes() == raw, "Existing ledger differs")
    else:
        with path.open("xb") as f:
            f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def run():
    idx, versions, before = index()
    code = sources()
    ledger = []
    pairs = []
    for i, entry in enumerate(idx):
        a, b = one(i, entry, versions, before)
        ledger.extend(a)
        pairs.extend(b)
        if i % 100 == 0 or i == len(idx) - 1:
            print(now(), i + 1, "clips", len(ledger), "versions", flush=True)
    counts = Counter((r["condition"], r["draw"]) for r in ledger)
    need(
        len(counts) == 52
        and set(counts.values()) == {773}
        and len(pairs) == 2319
        and code == sources(),
        "Incomplete verification",
    )
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    summary = [
        dict(
            condition=c,
            draw=d,
            clips=n,
            **{
                k: sum(r[k] for r in ledger if (r["condition"], r["draw"]) == (c, d))
                for k in ("offsets", "missing")
            },
        )
        for (c, d), n in counts.items()
    ]
    receipt = dict(
        schema="atsr.ws41.pairing.verify.v1",
        split="validation",
        clips=773,
        videos=8,
        versions=len(ledger),
        per_clip=52,
        draws=len(pairs),
        seeds=list(p.SEEDS),
        domain=p.DATA,
        protocol=p.PROTOCOL,
        offset_protocol_suffix=p.SUFFIX,
        equal_ws3_offsets=3 * len(pairs),
        equal_ws6_versions=len(idx) * 25,
        long_pair="Part-10f, WS-S1/WS-S2, exclude Rand and Part-10f in WS-S2",
        labels=False,
        test=False,
        training=False,
        formal=False,
        totals={
            k: sum(r[k] for r in pairs)
            for k in (
                "planned",
                "rand",
                "part",
                "long",
                "c14",
                "c14_retries",
                "order_retries",
                "direction_retries",
            )
        },
        workdir={
            "ledger.csv": table(WORK / "ledger.csv", ledger),
            "pairs.csv": table(WORK / "pairs.csv", pairs),
        },
        files={"versions.csv": table(OUT / "versions.csv", summary)},
        sources=code,
        python=platform.python_version(),
        numpy=np.__version__,
    )
    path = OUT / "receipt.json"
    if path.exists():
        need(read(path) == receipt, "Existing receipt differs")
    else:
        save(path, receipt)
    verify_files(WORK, receipt["workdir"])
    verify_files(OUT, receipt["files"])
    print(path, sha(path), receipt["totals"], flush=True)


if __name__ == "__main__":
    run()
