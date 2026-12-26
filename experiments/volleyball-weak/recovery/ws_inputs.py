"""Reuse WS-5 inputs and the fixed SCG decisions, adding a disjoint C14 draw."""

from pathlib import Path
import platform
import subprocess
import numpy as np
import yaml
from branch import BASE, WORK as PREV, OUT as PRIOR, check
from validation_candidates import VERSIONS as OLD, compose
from ws_trace import rows, table, trace
from utils.io import bits, sha, need, read, save, now, verify_files, observed
from utils.experiment.volleyball_weak.roster import roster
from utils.experiment.volleyball_weak.archive import ROOT, DATA, EXPERIMENT
import whole41

HERE = Path(__file__).resolve().parent
BATCH = "ws-recovery-20261227"
WORK, OUT = (EXPERIMENT / p / BATCH for p in ("workdir", "results"))
VERSIONS = OLD + [(14, d) for d in (1, 2, 3)]
SELECT = EXPERIMENT / "scg/selection.yaml"


def registry():
    cfg = check()
    ref = yaml.safe_load(SELECT.read_bytes())
    verify_files(ROOT, ref["matches_sha256"])
    prior = read(PRIOR / "receipt.json")
    verify_files(PRIOR, prior["files"])
    verify_files(ROOT, prior["sources"])
    need(
        ref["gate"]
        == read(ROOT / "experiments/nba/frozen/protocol.json")["gate"]
        == yaml.safe_load(
            (ROOT / "atsr/resources/volleyball/atsr_1.0.0.yaml").read_bytes()
        )["gate"]
        and ref["pad"] == cfg["grid"][0]
        and ref["validation_run"] == PREV.name
        and ref["target"] == "WS-41"
        and not ref["training_allowed"]
        and not ref["official_test_allowed"],
        "protocol mismatch",
    )
    need(
        sha(PREV / "sealed.csv") == read(PRIOR / "seal.json")["index"]
        and sha(PREV / "prepared.csv") == read(PRIOR / "prepared.json")["index"]
        and sha(PREV / "gate.csv") == read(PRIOR / "gate.json")["seal"],
        "WS-5 seal",
    )
    arms = read(PRIOR / "gate.json")["arms"]
    a = next(x for x in arms if x["arm"] == ref["validation_arm"])
    need(
        (a["policy"], a["threshold"])
        == (ref["gate"]["no_virtual"], ref["gate"]["threshold"])
        == ("F1", 0.18359375),
        "choice",
    )
    return ref


def prepared(i, entry):
    p = BASE / f"public/{i:04d}.npy"
    m = PREV / f"masks/{i:04d}.npz"
    x = np.load(p, mmap_mode="r")[:7]
    need(
        int(entry["index"]) == i
        and bits(x) == entry["public"]
        and sha(m) == entry["masks"],
        "unverified input",
    )
    with np.load(m) as masks:
        xy = compose(x, masks)
    need(bits(xy) == entry["xy"], "XY changed")
    return xy


def prepare():
    ref = registry()
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    (WORK / "public").mkdir()
    (WORK / "private").mkdir()
    report = []
    entries = rows(PREV / "prepared.csv")
    names = roster()["validation"]
    need(len(names) == len(entries) == 773, "incomplete validation")
    for i, (sid, info) in enumerate(
        zip(names, rows(BASE / "private.csv"), strict=True)
    ):
        need(sid == info["sample_id"], "wrong roster")
        xy = prepared(i, entries[i])
        need(bits(xy[0]) == info["xy_sha256"], "original mismatch")
        v, t = sid.split("-")
        ball = np.loadtxt(
            DATA / "volleyball_ball_annotation" / v / (t + ".txt"), dtype=np.float64
        )
        need(
            ball.shape == (41, 2)
            and bits(ball) == info["ball_sha256"]
            and np.isfinite(ball).all(),
            "ball mismatch",
        )
        cases = []
        records = []
        for d in range(1, 4):
            q, m, r = whole41.prepare(xy[0], sid, d)
            whole41.verify_mask(xy[0], m, r)
            need(
                np.array_equal(observed(q), observed(xy[0]) & ~m)
                and np.array_equal(q[~m], xy[0][~m])
                and not q[m].any(),
                "wrong C14 input",
            )
            cases.append(q)
            records.append(r)
        pub = WORK / f"public/{i:04d}.npz"
        priv = WORK / f"private/{i:04d}.json"
        np.savez(pub, xy=np.stack(cases), ball=ball)
        save(priv, records)
        report.append(
            dict(index=i, xy=entries[i]["xy"], public=sha(pub), private=sha(priv))
        )
    table(WORK / "inputs.csv", report)
    save(
        OUT / "inputs.json",
        dict(
            time=now(),
            batch=BATCH,
            split="validation",
            clips=773,
            videos=8,
            versions=VERSIONS,
            frames=41,
            conditions="WS-5 C0 once, C1-C7 and new Part-41f C14 each three draws",
            seeds=read(PRIOR / "training_manifest.json")["seeds"],
            selection=ref,
            source=sha(SELECT),
            prior=sha(PRIOR / "receipt.json"),
            index=sha(WORK / "inputs.csv"),
            test=False,
            training=False,
            labels=False,
            git_head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            numpy=np.__version__,
            python=platform.python_version(),
            code={
                str(p.relative_to(ROOT)): sha(p)
                for p in (Path(__file__).resolve(), Path(whole41.__file__))
            },
        ),
    )


def batches():
    ref = registry()
    reg = read(OUT / "inputs.json")
    verify_files(ROOT, reg["code"])
    need(
        reg["selection"] == ref
        and sha(WORK / "inputs.csv") == reg["index"]
        and reg["source"] == sha(SELECT),
        "stale inputs",
    )
    cuts = read(PRIOR / "training_grid.json")["thresholds"]
    col = cuts.index(ref["gate"]["threshold"])
    for i, (input_row, old, seal, rec) in enumerate(
        zip(
            *(
                rows(p)
                for p in (
                    WORK / "inputs.csv",
                    PREV / "prepared.csv",
                    PREV / "sealed.csv",
                    PREV / "gate.csv",
                )
            ),
            strict=True,
        )
    ):
        p = WORK / f"public/{i:04d}.npz"
        pred = PREV / f"sealed/{i:04d}.npz"
        need(
            i == int(input_row["index"]) == int(seal["index"]) == int(rec["index"])
            and sha(p) == input_row["public"]
            and sha(pred) == seal["sha256"],
            "invalid file",
        )
        with np.load(p) as data:
            extra, ball = data["xy"], data["ball"]
        raw = np.concatenate((prepared(i, old), extra))
        with np.load(pred) as z:
            idx, cand, accepted, rej = (
                z["idx"].astype(int),
                z["candidate"],
                z["accepted"],
                z["rejected"],
            )
        counts = np.load(PREV / f"decisions/{i:04d}.npy")
        need(
            bits(counts) == rec["decisions"]
            and np.array_equal(accepted, counts[0] > col),
            "wrong gate",
        )
        selected = tuple(idx[accepted].T)
        flags = np.zeros(raw.shape[:-1], bool)
        flags[selected] = True
        corrected = raw.copy()
        corrected[selected] = cand[accepted]
        need(
            flags.sum() == accepted.sum()
            and not flags[:22][rej].any()
            and not flags[22:].any(),
            "invalid offsets",
        )
        yield i, raw, ball, flags, corrected, rej


def c14_reject(x):
    state = trace(x)
    need(
        state["reject"] == 1
        and not state["can"].any()
        and not state["peak"].any()
        and np.any(state["explicit_missing"].all(0)),
        "unexpected PAD path in C14",
    )
    return True


if __name__ == "__main__":
    prepare()
