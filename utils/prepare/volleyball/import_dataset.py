"""Validate an original Volleyball tree, optionally copying it to an independent destination."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from atsr.recognizers.profiles import digest, verify

GROUPS = {
    "joints": ("*/*.pickle", 4830, "01a688d86c1746616d36deb42e3d420a348edc27e834fc3e212cb1a688ff8135"),
    "volleyball_ball_annotation": (
        "*/*.txt",
        4830,
        "119f8e4f87795f86268935a0c06c4ab12258496390862ca09b646ba3e0fc23fa",
    ),
    "videos": ("*/annotations.txt", 55, "75cd900fcec5f217ef616786b0a02800d035086966f7053a950a706177644905"),
}
TRACKS = {
    "tracks_normalized_with_person_action_label.pkl": "e8d5497fd382b62594c6d7e7b6ce1df4777619eb963d2985dbaf985add5d1499",
    "tracks_normalized.pkl": "0194e5923546a1d9c0c5bd50c702c565a73cccfda9c17f04f862b420bbf73578",
}


def inventory(root):
    root = Path(root).resolve()
    records = {}
    groups = {}
    for folder, (pattern, count, expected) in GROUPS.items():
        by_id = {}
        for path in (root / folder).glob(pattern):
            if not path.resolve().is_relative_to(root):
                raise ValueError(f"External dataset dependency: {path}")
            clip = path.parent.name if folder == "videos" else f"{path.parent.name}-{path.stem}"
            by_id[clip] = records[str(path.relative_to(root))] = digest(path)
        aggregate = hashlib.sha256("".join(f"{key} {by_id[key]}\n" for key in sorted(by_id)).encode())
        if len(by_id) != count or aggregate.hexdigest() != expected:
            raise ValueError(f"{folder} differs from the registered original archive")
        groups[folder] = set(by_id)
    if groups["joints"] != groups["volleyball_ball_annotation"]:
        raise ValueError("Pose and ball clip IDs differ")
    for name, checksum in TRACKS.items():
        if not (root / name).resolve().is_relative_to(root):
            raise ValueError(f"External dataset dependency: {name}")
        records[name] = verify(root / name, checksum)
    return records


def prepare(source, target):
    records = inventory(source)
    target.mkdir(parents=True, exist_ok=True)
    for name, checksum in records.items():
        dest = target / name
        if not dest.resolve().is_relative_to(target.resolve()):
            raise ValueError(f"Destination points outside archive: {dest}")
        if dest.exists() or dest.is_symlink():
            verify(dest, checksum)
    for name, checksum in records.items():
        dest = target / name
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as staging:
            file = Path(staging) / "asset"
            shutil.copyfile(source / name, file)
            verify(file, checksum)
            try:
                os.link(file, dest)
            except FileExistsError:
                verify(dest, checksum)
    installed = inventory(target)
    if installed != records:
        raise ValueError("Installed dataset differs from source")
    return installed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--destination", type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    args = p.parse_args()
    records = prepare(args.source, args.destination) if args.destination else inventory(args.source)
    args.manifest.write_text(json.dumps(records, sort_keys=True, indent=2) + "\n")
    print(f"{len(records)} files verified")


if __name__ == "__main__":
    main()
