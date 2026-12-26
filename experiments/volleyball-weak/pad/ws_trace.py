"""WS-41 的原生训练分数。共同 20 帧仅核对包内实现，不拼入标定样本。"""

import csv
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
import platform
import re
import subprocess

import numpy as np
import yaml

from atsr.pad.gap_endpoint_indexer import _temporary
from atsr.pad.missing_state_parser import parse_observations
from atsr.pad.temporal_offset_detector import _body_scale
from utils.experiment.predict import pad_components, pad_trace
from utils.experiment.volleyball_weak.archive import DATA, EXPERIMENT, ROOT
from utils.experiment.volleyball_weak.native import COMMON, read_clip
from utils.experiment.volleyball_weak.roster import register
from utils.experiment.volleyball_weak.verify import rows, verify
from utils.io import bits, need, now, read, save, sha
from independent import check_native

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "calibration.yaml"


def plan():
    need(
        sha(CONFIG)
        == "d81c32d118ed71187c5b65059ddb925cdea799d51df6c352313859990217584d",
        "Unexpected WS-41 plan",
    )
    return yaml.safe_load(CONFIG.read_bytes())


def sources():
    paths = [
        CONFIG,
        Path(__file__).resolve(),
        HERE / "independent.py",
        ROOT / "utils/io.py",
        ROOT / "utils/experiment/predict/pad_components.py",
        ROOT / "utils/experiment/predict/pad_trace.py",
        ROOT / "atsr/resources/volleyball/parameters.json",
        *(ROOT / "atsr/pad").glob("*.py"),
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def location(run, parent="workdir"):
    need(
        re.fullmatch(r"ws-pad-[A-Za-z0-9_-]+", run)
        and parent in ("workdir", "results"),
        "Invalid run",
    )
    path = EXPERIMENT / parent / run
    need(path.resolve() == path, "Unexpected alias")
    return path


def registered():
    cfg = plan()
    base = EXPERIMENT / "workdir" / cfg["input_run"]
    need(
        verify(base)["receipt_sha256"] == cfg["training_receipt"],
        "WS-0 evidence changed",
    )
    groups, members = register(base / "import")
    pairs = rows(base / "train/pairing.csv")
    need([p["sample_id"] for p in pairs] == groups["train"], "Wrong split")
    return pairs, members, read(base / "train/WS-41/summary.json")["counts"]


def trace(xy):
    n = len(xy)
    need(
        n in (41, 20)
        and xy.shape == (n, 12, 17, 2)
        and xy.dtype.kind in "fiu"
        and np.isfinite(xy).all(),
        "Expected finite WS-41 xy or common 20-frame check",
    )
    raw, values, _, obs, present, missing = parse_observations(
        xy, None, None, SimpleNamespace(n_frames=n, n_joints=17)
    )
    tmp = _temporary(values, obs, missing)
    temp = tmp["temporary"]
    scale, used = _body_scale(temp)
    reject = int(
        not (
            np.isfinite(temp[:, present]).all()
            and np.any(temp[:, present] != 0, axis=-1).all()
        )
    )
    pre = np.full((n - 2, 12, 17), np.nan)
    ref = np.full((n - 2, 12, 2), np.nan)
    if not reject:
        d = temp[:-2] - 2 * temp[1:-1] + temp[2:]
        ref[:, present] = np.median(d, axis=2)[:, present]
        usable = present & np.isfinite(scale) & (scale > 0)
        np.divide(
            np.linalg.norm(d - ref[:, :, None], axis=-1),
            2 * scale[None, :, None],
            out=pre,
            where=usable[None, :, None],
        )
    valid = np.isfinite(pre)
    domain = obs[2:-2]
    can = domain & valid[:-2] & valid[1:-1] & valid[2:]
    return dict(
        raw=raw,
        observed=obs,
        occupied=present,
        explicit_missing=missing,
        scale=scale,
        scale_valid_frames=used,
        reference_vector=ref,
        pre_score=pre,
        can=can,
        peak=pad_components.peak_mask(pre, can),
        score=np.where(domain, pre[1:-1], np.nan),
        reject=reject,
        **tmp,
    )


def parity(xy):
    reference = pad_trace.trace(xy)
    trial = trace(xy)
    for field, value in trial.items():
        need(
            np.array_equal(value, reference[field], equal_nan=True),
            f"WS-20 parity: {field}",
        )


def measure(xy):
    z = trace(xy)
    check_native(xy, z)
    parity(xy[COMMON])
    seen = z["observed"]
    need(
        np.array_equal(xy[seen], z["temporary"][seen])
        and not (seen & z["filled"]).any(),
        "MCTI changed observations",
    )
    data = {k: z[k] for k in ("can", "peak", "score")}
    data["domain"] = seen[2:-2]
    for k in ("MedSub", "ScaleNorm"):
        variant = pad_components.variant(z, k)
        data[k] = variant["scores"][1:-1]
        data[k + "_peak"] = variant["selected"]
    counts = dict(
        observed=int(seen.sum()),
        native=int(z["explicit_missing"].sum()),
        filled=int(z["filled"].sum()),
        slots_empty=int((~z["occupied"]).sum()),
        invalid_scales=int(
            (z["occupied"] & ~(np.isfinite(z["scale"]) & (z["scale"] > 0))).sum()
        ),
        rejected=z["reject"],
        domain=int(data["domain"].sum()),
        included=int(z["can"].sum()),
        peaks=int(z["peak"].sum()),
    )
    return data, counts


def table(path, records):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def extract(run):
    dst = location(run)
    need(not dst.exists(), "Choose a fresh run name")
    code = sources()
    pairs, members, old = registered()
    dst.mkdir(parents=True)
    items, files = [], []
    for video, group in groupby(pairs, key=lambda p: p["sample_id"].split("-")[0]):
        results = []
        for pair in group:
            sid = pair["sample_id"]
            raw = read_clip(DATA, *sid.split("-"), hashes=members)
            for field in ("pose", "ids", "ball"):
                need(
                    bits(getattr(raw, field)) == pair[field + "_sha256"],
                    f"Input changed: {sid} {field}",
                )
            xy = raw.pose[..., :2].astype(np.float64)
            xy.setflags(write=False)
            data, counts = measure(xy)
            results.append(data)
            items.append(dict(sample_id=sid, xy_sha256=bits(xy), **counts))
        path = dst / f"{video}.npz"
        with path.open("xb") as stream:
            np.savez(
                stream, **{k: np.stack([x[k] for x in results]) for k in results[0]}
            )
        files.append(dict(video=video, clips=len(results), sha256=sha(path)))
        print(now(), video, len(items), flush=True)
    totals = {k: sum(row[k] for row in items) for k in counts}
    need(
        len(files) == 31 and len(items) == 2720 and code == sources(),
        "Incomplete or changed run",
    )
    for new, key in (
        ("observed", "observed"),
        ("native", "native"),
        ("slots_empty", "slots_empty"),
        ("domain", "centers_e"),
    ):
        need(totals[new] == old[key], f"WS-0 denominator mismatch: {key}")
    table(dst / "clips.csv", items)
    table(dst / "videos.csv", files)
    receipt = dict(
        schema="atsr.ws41.pad-trace.v1",
        time=now(),
        plan=plan(),
        source_sha256=code,
        git_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        python=platform.python_version(),
        numpy=np.__version__,
        labels_used=False,
        heldout_frames_used=False,
        seed=None,
        clips=len(items),
        videos=len(files),
        totals=totals,
        checks=dict(native_41=len(items), package_20=len(items)),
        indices={k: sha(dst / k) for k in ("clips.csv", "videos.csv")},
    )
    save(dst / "trace.json", receipt)
    print(totals)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    extract(parser.parse_args().run)
