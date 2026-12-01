"""Compare the public 1.0.0 entry point with the sealed Full/V4 development outputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import cache, partial
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import yaml

from atsr import recognition_features, repair_window
# An explicitly supplied, read-only historical project is required only for this comparison.
from pathlib import Path
ROOT = Path(os.environ["ATSR_REPLAY_REFERENCE"]).resolve() if "ATSR_REPLAY_REFERENCE" in os.environ else None
C2, C3 = "runs/r2_c2_v1", "runs/r2_c3_v1"
PARENT = "81b009579df15754a3e9dd92b997a6f541fb63b9"
INPUT = ROOT.parent / "PAD-Pilot/runs/e1_v1/inputs" if ROOT else None
OBS = INPUT / "observations" if INPUT else None

def read(path):
    return json.loads(Path(path).read_bytes())

def require(test, message):
    if not test:
        raise ValueError(message)

def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

VERSIONS = ("P0", *(f"P{i}_s{j}" for i in range(1, 8) for j in (1, 2, 3)))
METRICS = ("windows", "alarms", "available", "accepted", "offset_changed", "explicit_missing",
           "recovered", "remaining", "span_fallback", "feature_matches")


def file_check(path, expected):
    measured = sha(path)
    require(measured == expected, f"SHA-256 differs for {path}: expected {expected}, obtained {measured}")
    return measured


def tracked(name):
    content = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{PARENT}:{name}"])
    return file_check(ROOT / name, hashlib.sha256(content).hexdigest())


def bits(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@cache
def roster_ball():
    audit = read(ROOT / C2 / "asset_audit.json")
    crosswalk = ROOT / "runs/r1_v1/predictions/ordered_development.json"
    file_check(crosswalk, audit["crosswalk_sha256"])
    file_check(INPUT / "samples.json", audit["roster_sha256"])
    cross, names = read(crosswalk), read(INPUT / "samples.json")
    ids = np.asarray(cross["row_ids"], dtype=int)
    require(names == cross["names"] and len(names) == len(set(names)) == len(set(ids)) == 773 and
            {int(k.split("-")[0]) for k in names} == {2,3,6,30,32,40,52,54}, "Development roster")
    source = np.load(ROOT.parent / "data/generated/volleyball/train_object_data.npy", mmap_mode="r", allow_pickle=False)
    balls = source[ids, 10:30, 0, :2]
    require(bits(balls) == cross["ball_sha256"] == audit["original_ball_sha256"], "Development ball")
    return names, balls


def install_guard():
    project = ROOT.parents[2]
    def check(event, args):
        if event not in ("open", "os.listdir", "os.scandir") or not args or not isinstance(args[0], (str,bytes,os.PathLike)):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        if path.is_relative_to(project) and (
            any(x in path.parts for x in ("official_eval", "official_eval_v1", "evaluation_only", "scoring", "scores"))
            or path.name in ("train_label.pkl", "train_data.npy", "sample_labels.json")
            or (path.is_relative_to(ROOT.parent / "data") and
                (path.name.startswith(("test_", "val_")) or "videos" in path.parts))):
            raise PermissionError(f"Prohibited replay input: {path}")
    sys.addaudithook(check)


def same(actual, expected, location):
    if (actual.shape != expected.shape or actual.dtype != expected.dtype or
            not np.array_equal(actual, expected, equal_nan=actual.dtype.kind == "f")):
        raise ValueError("C4 / frozen Full discrepancy: " + location)


def select_rows(index, row):
    bounds = np.searchsorted(index[:, 0], [row, row + 1])
    return slice(*bounds)


def sparse_checks(out, history, receipt, row, label):
    for prefix, record, fields in [
            ("Full_r_", out.candidates, receipt["candidate_fields"]),
            ("Full_e_", out.evidence, receipt["evidence_fields"]),
            ("missing_", out.missing_endpoints, receipt["missing_fields"])]:
        index = history["missing_idx" if prefix == "missing_" else "Full_r_idx"]
        section = select_rows(index, row)
        for field in fields:
            actual, expected = record[field], history[prefix + field][section]
            if field == "idx":
                require((actual[:,0] == 0).all(), label + " public single-window index")
                actual, expected = actual[:,1:], expected[:,1:]
            if actual.dtype.kind == "U":
                actual = actual.astype(expected.dtype)
            same(actual, expected, label + " " + prefix + field)
    section = select_rows(history["Full_r_idx"], row)
    same(out.evidence_source.astype("S16"), history["Full_branch"][section], label + " evidence route")
    idx = tuple(out.candidates["idx"][:,1:].T)
    same(out.offset_accepted[idx], history["Full_accept"][section], label + " write decision")
    require(int(out.offset_accepted.sum()) == int(history["Full_accept"][section].sum()), label + " write count")


def one_version(version, smoke):
    names, balls = roster_ball()
    h2 = ROOT / C2 / "coordinates" / version
    h3 = ROOT / C3 / "coordinates" / version
    pred = ROOT / C2 / "predictions" / version / "V4"
    for folder in (h2, h3, pred):
        tracked(str((folder / "receipt.json").relative_to(ROOT)))
    c2, c3, prediction = [read(home / "receipt.json") for home in (h2, h3, pred)]
    file_check(h2 / "receipt.json", c3["parent_coordinates"])
    file_check(pred / "receipt.json", read(ROOT / C2 / "predictions_frozen.json")["entries"][version+"/V4"])
    raw_path = OBS / (version + ".npy")
    inputs = read(ROOT / C2 / "asset_audit.json")["version_inputs"][version]
    sources = {"raw": file_check(raw_path, inputs["pad"]["raw"])}
    for home, receipt, keys in ((h2,c2,("V4.npy","masks.npz")),
                                (h3,c3,("sparse.npz",)), (pred,prediction,("input_and_alias.csv.gz",))):
        for key in keys:
            sources[str((home / key).relative_to(ROOT))] = file_check(home/key, receipt["files"][key])
    raw, final = [np.load(path,mmap_mode="r",allow_pickle=False) for path in (raw_path, h2 / "V4.npy")]
    with np.load(h2 / "masks.npz",allow_pickle=False) as z:
        masks = {key: np.unpackbits(z[key], axis=-1, count=17).astype(bool)
                 for key in ("observed","explicit_missing","V4_remain","V4_changed")}
    with np.load(h3 / "sparse.npz",allow_pickle=False) as z:
        history = {key: z[key] for key in z.files if key.startswith(("Full_", "missing_"))}
    with gzip.open(pred / "input_and_alias.csv.gz","rt",encoding="utf-8-sig",newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len(names) == len(raw) == len(final) and raw.shape == (773,20,12,17,2),
            version + " input dimensions")
    totals = dict.fromkeys(METRICS, 0)
    feature_digest = hashlib.sha256()
    for i in ((0,605) if smoke else range(len(raw))):
        reference = rows[i]
        label = version + "/" + names[i]
        require(int(reference["row"]) == i and reference["sample_id"] == names[i], label + " row")
        result = repair_window(raw[i])
        same(result.coordinates, final[i], label + " repaired coordinates")
        for field, values in (("observed", result.pad.observed), ("explicit_missing",result.pad.explicit_missing),
                            ("V4_remain",result.M_remain), ("V4_changed",result.offset_changed)):
            same(values, masks[field][i], label + " " + field)
        same(result.missing_recovered, masks["explicit_missing"][i] & ~masks["V4_remain"][i], label+" recovered")
        same(result.post_valid, masks["observed"][i] | result.missing_recovered, label+" post_valid")
        sparse_checks(result, history, c3, i, label)
        feature = bits(recognition_features(result, balls[i]).astype(np.float32))
        require(feature == reference["features_sha256"] and bits(balls[i]) == reference["ball_sha256"], label+" MP-GCN input")
        feature_digest.update(bytes.fromhex(feature))
        counts = (1, len(result.candidates["idx"]), result.candidates["available"].sum(),
                  result.offset_accepted.sum(), result.offset_changed.sum(), result.pad.explicit_missing.sum(),
                  result.missing_recovered.sum(), result.M_remain.sum(), result.candidates["fallback_used"].sum(), 1)
        for key, value in zip(METRICS, counts, strict=True):
            totals[key] += int(value)
    if not smoke:
        for key, expected_key in (("alarms","candidates"),("accepted","V4_write"),("offset_changed","V4_modified"),
                                  ("span_fallback","O0_span_fallback")):
            require(totals[key] == c2["counts"][expected_key], version + " total " + key)
        require(feature_digest.hexdigest() == prediction["model_input_features_sha256"], version+" all feature hashes")
    print(f"{version}: {totals['windows']} windows, {totals['alarms']} alarms matched", flush=True)
    return dict(version=version, **totals, feature_sha256=feature_digest.hexdigest(), source_sha256=sources)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if ROOT is None:
        parser.error("Set ATSR_REPLAY_REFERENCE to the historical AT-SR project")
    assets = {"reference_commit": PARENT, "reference": str(ROOT)}
    versions = ("P0","P5_s1","P6_s1","P7_s1") if args.smoke else VERSIONS
    with ProcessPoolExecutor(max_workers=args.workers, initializer=install_guard) as pool:
        rows = list(pool.map(partial(one_version, smoke=args.smoke), versions))
    totals = {key: sum(row[key] for row in rows) for key in METRICS}
    require(totals["windows"] == (8 if args.smoke else 17006) and
            totals["explicit_missing"] == totals["recovered"] + totals["remaining"], "Replay coverage")
    result = dict(version="1.0.0", success=True, smoke=args.smoke, totals=totals, sources=assets, versions=rows,
                  expected="C2 V4 coordinates, masks and model inputs; C3 Full candidates, evidence, decisions and missing endpoints",
                  python=platform.python_version(), numpy=np.__version__, pyyaml=yaml.__version__,
                  new_model_forwards=0, official_test_access=False, label_access=False)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    content = json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2) + "\n"
    if args.out.exists():
        require(args.out.read_text()==content, "Existing receipt differs; use a separate replay output.")
    else:
        args.out.write_text(content)
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    main()
