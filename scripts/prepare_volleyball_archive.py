"""Prepare the full local Volleyball archive from the project's frozen experiment assets."""
import argparse
import hashlib
import json
import os
import pickle
import shutil
import tempfile
from pathlib import Path

import yaml

from atsr.recognizers.profiles import digest, verify
from evaluation.paired.frozen import FrozenSplit
from evaluation.paired.pose_metadata import joint_metadata_root, prepare_metadata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/volleyball"
RAW_SHA256 = {
    "joints": "01a688d86c1746616d36deb42e3d420a348edc27e834fc3e212cb1a688ff8135",
    "volleyball_ball_annotation": "119f8e4f87795f86268935a0c06c4ab12258496390862ca09b646ba3e0fc23fa",
}
ANNOTATIONS_SHA256 = "75cd900fcec5f217ef616786b0a02800d035086966f7053a950a706177644905"
TRACKS_SHA256 = {
    "tracks_normalized_with_person_action_label.pkl": "e8d5497fd382b62594c6d7e7b6ce1df4777619eb963d2985dbaf985add5d1499",
    "tracks_normalized.pkl": "0194e5923546a1d9c0c5bd50c702c565a73cccfda9c17f04f862b420bbf73578",
}


def read(path):
    return json.loads(path.read_bytes())


def install(src, dst, expected=None, link=False):
    """Verify existing copies before reuse. Frozen arrays can share immutable storage."""
    if expected is None:
        expected = digest(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        verify(src, expected)
        if link:
            if dst.is_symlink() and not dst.exists():
                dst.unlink()
            try:
                dst.symlink_to(src.resolve())
            except FileExistsError:
                if not dst.is_file():
                    raise
        else:
            with tempfile.TemporaryDirectory(dir=dst.parent) as stage:
                completed = Path(stage) / dst.name
                shutil.copy2(src, completed)
                verify(completed, expected)
                try:
                    os.link(completed, dst)
                except FileExistsError:
                    pass  # A concurrent prepare installed its copy. Verify it below.
    verify(dst, expected)
    return expected


def raw_inventory(history, names, dataset):
    metadata_root = joint_metadata_root(ROOT, dataset)
    raw = history / "data/raw/volleyball"
    result = {}
    for directory, suffix in (("joints", ".pickle"), ("volleyball_ball_annotation", ".txt")):
        paths = {f"{p.parent.name}-{p.stem}": p for p in (raw / directory).glob(f"*/*{suffix}") if p.stem.isdecimal()}
        if paths.keys() != names:
            raise ValueError(f"{directory} inventory differs from official rosters")
        identity = hashlib.sha256()
        hashes = {name: digest(src) for name, src in paths.items()}
        for name, sha in sorted(hashes.items()):
            identity.update(f"{name} {sha}\n".encode())
        if identity.hexdigest() != RAW_SHA256[directory]:
            raise ValueError(f"Historical raw {directory} differs from baseline")
        for name, src in paths.items():
            dst = DATA / "raw" / src.relative_to(raw)
            install(src, dst, hashes[name])
            if directory == "joints":
                video, anchor = map(int, name.split("-"))
                metadata = metadata_root / str(video) / f"{anchor}.npz"
                prepare_metadata(dst, metadata, range(anchor-10, anchor+10), 12)
        result[directory] = {"clips": len(paths), "ordered_id_and_sha256": identity.hexdigest()}
    annotations = {v: Path("videos", v, "annotations.txt") for v in {i.split("-")[0] for i in names}}
    labels = hashlib.sha256()
    source_hashes = {}
    for video, rel in sorted(annotations.items()):
        sha = digest(raw / rel)
        labels.update(f"{video} {sha}\n".encode())
        source_hashes[rel] = sha
    if labels.hexdigest() != ANNOTATIONS_SHA256:
        raise ValueError("Historical group annotation fingerprint differs")
    for rel, expected in source_hashes.items():
        install(raw / rel, DATA / "raw" / rel, expected)
    result["offline_annotations"] = {"videos": len(annotations), "ordered_video_and_sha256": labels.hexdigest()}
    name = "tracks_normalized_with_person_action_label.pkl"
    result[name] = install(raw / name, DATA / "raw" / name, TRACKS_SHA256[name])
    boxes = DATA / "raw/tracks_normalized.pkl"
    result[boxes.name] = verify(boxes, TRACKS_SHA256[boxes.name])
    return result


def prepare(history):
    index = history / "data/generated_manifest.json"
    verify(index, "993209775067ccba00821df066329b75918fb5c95f552e72e3b6b2347de40010")
    generated = read(index)["files"]
    split_file = history / "round3/runs/main2/generated/split.json"
    verify(split_file, "b774a311182b20fc2397af36099f856798c06648a0cba69da2320c058e3a594d")
    partition = read(split_file)
    rosters = {p.stem: read(p) for p in (DATA / "splits").glob("*.json")}
    for phase, split in (("train", "official_train"), ("eval", "official_test")):
        record = next(r for r in generated if Path(r["path"]).name == f"{phase}_label.pkl")
        labels = history / record["path"]
        verify(labels, record["sha256"])
        with labels.open("rb") as stream:
            ordered_ids = [row[1] for row in pickle.load(stream)]
        if ordered_ids != rosters[split]:
            raise ValueError(f"{split} roster order differs from historical MP-GCN input")
    for split, key in (("development", "holdout_videos"), ("calibration", "calibration_videos")):
        videos = set(partition[key])
        expected = [i for i in rosters["official_train"] if int(i.split("-")[0]) in videos]
        if expected != rosters[split]:
            raise ValueError(f"{split} roster differs from historical ordered partition")
    train, test = set(rosters["official_train"]), set(rosters["official_test"])
    development, calibration = set(rosters["development"]), set(rosters["calibration"])
    if train & test or development & calibration or development | calibration != train:
        raise ValueError("Split membership differs")
    counts = {}
    for split, (n_clips, n_videos) in {"official_train": (3493, 39), "official_test": (1337, 16),
                                       "calibration": (2720, 31), "development": (773, 8)}.items():
        names = rosters[split]
        videos = sorted({int(name.split("-")[0]) for name in names})
        if len(names) != len(set(names)) or (len(names), len(videos)) != (n_clips, n_videos):
            raise ValueError(f"Invalid inventory: {split}")
        counts[split] = dict(clips=len(names), videos=videos, sha256=digest(DATA / "splits" / f"{split}.json"))
    dataset = yaml.safe_load((ROOT / "config/datasets/volleyball_group.yaml").read_bytes())
    raw = raw_inventory(history, train | test, dataset)
    derived = {}
    for record in generated:
        src = history / record["path"]
        derived[src.name] = install(src, DATA / "derived/mpgcn" / src.name, record["sha256"])
    archives = {}
    for split, source in (("development", history / "PAD-Pilot/runs/e1_v1/inputs/observations"),
                          ("official_test", history / "AT-SR/official_eval/runs/official_eval_v1/inputs")):
        frozen = FrozenSplit(ROOT, dataset["id"], split, dataset["frozen_manifests"][split])
        records = {}
        for key, rec in frozen.versions.items():
            path = frozen.directory / rec["path"]
            records[key] = install(source / rec["path"], path, rec["sha256"], link=True)
            frozen.array(key)
        archives[split] = records
    return dict(status="full archive verified", splits=counts, raw=raw, derived=derived, frozen=archives)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", type=Path, required=True, help="root containing data, PAD-Pilot and AT-SR")
    p.add_argument("--receipt", type=Path, required=True)
    args = p.parse_args()
    result = prepare(args.history.resolve())
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(result["status"])
