"""Build shared observable inputs once. Only preparation writes the separate scoring truth."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from filelock import FileLock

from atsr.recognizers.profiles import digest, verify
from ..config import Experiment
from utils.io import observed, read, save
from .missing import missing_mask
from .replay import replay_clip, replay_file
from .offset import add_offsets
from utils.readers.clip import Clip, frame_offsets
from utils.readers.registry import checked_samples, reader_type, reader_identity, sample_seed
from utils.readers.anatomy import COCO, joint_names, canonical_names, normalize


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def perturb(raw, operations, seed, *, names=COCO, valid=None):
    if set(operations) - {"missing", "offset"}:
        raise ValueError("Unknown perturbation")
    valid = observed(raw) if valid is None else valid
    # Hide finite placeholders excluded by the native observation mask; preserve PAD's nonfinite state.
    reference = np.asarray(raw, dtype=np.float64)
    masked = ~valid & np.isfinite(reference).all(axis=-1) & np.any(reference != 0, axis=-1)
    if masked.any():
        reference = reference.copy()
        reference[masked] = 0
    xy = reference.copy()
    mask_rng, pick_rng, angle_rng = np.random.SeedSequence(seed).spawn(3)
    missing = missing_mask(xy, valid, operations.get("missing"), mask_rng)
    offset = add_offsets(
        xy, reference, valid & ~missing, operations.get("offset"), names, pick_rng, angle_rng
    )
    xy[missing] = 0
    return xy, missing, offset


def request(exp, condition):
    if "replay" in condition:
        if set(condition) != {"id", "replay"} or set(condition["replay"]) != set(exp.spec["samples"]):
            raise ValueError("Archived inputs require one bound file per selected sample")
    elif (
        set(condition) - {"id", "seed", "operations"}
        or type(condition.get("seed")) is not int
        or condition["seed"] < 0
    ):
        raise ValueError("Invalid input version specification")
    return dict(
        schema=3,
        reader=reader_identity(exp.dataset["adapter"], reader_type(exp.dataset["adapter"])),
        dataset=exp.dataset,
        samples=exp.spec["samples"],
        split=exp.spec["split"],
        condition=condition,
    )


def location(exp, condition):
    key = fingerprint(request(exp, condition))
    return exp.directory / "workdir" / "inputs" / (condition["id"] + "-" + key[:16])


def check_manifest(exp, condition, folder):
    manifest = read(folder / "manifest.json")
    if (
        manifest["request"] != request(exp, condition)
        or set(manifest["files"]) != set(exp.spec["samples"])
        or manifest["identity"] != fingerprint({k: v for k, v in manifest.items() if k != "identity"})
    ):
        raise ValueError(f"Input version mismatch: {folder}")
    return manifest


def roster_path(exp):
    key = fingerprint(dict(dataset=exp.dataset, split=exp.spec["split"]))
    return exp.directory / "workdir" / "inputs" / "rosters" / (key + ".json")


def resolve_prepared_samples(exp):
    if "samples" not in exp.spec:
        roster = read(roster_path(exp))
        exp.spec["samples"] = checked_samples(roster["samples"])
    check_debug_samples(exp)


def check_debug_samples(exp):
    for stage, names in exp.spec.get("debug", {}).items():
        if set(names).difference(exp.spec["samples"]):
            raise ValueError(f"{stage}: debug sample is outside the requested roster")


def prepare(exp):
    dataset = reader_type(exp.dataset["adapter"])(exp)
    selected = exp.spec.get("samples")
    roster = checked_samples(dataset.samples(exp.spec["split"], selected))
    if selected is not None and selected != roster:
        raise ValueError("Dataset reader changed the explicit sample order")
    exp.spec["samples"] = roster
    check_debug_samples(exp)
    print(f"{exp.spec['split']}: {len(roster)} samples")
    for cond in exp.spec["conditions"]:
        target = location(exp, cond)
        target.parent.mkdir(parents=True, exist_ok=True)
        locks = target.parent / ".locks"
        locks.mkdir(exist_ok=True)
        with FileLock(str(locks / (target.name + ".lock"))):
            if target.exists():
                manifest = check_manifest(exp, cond, target)
                for sample, record in manifest["files"].items():
                    if "replay" in cond:
                        replay_file(exp, cond, sample)
                    if dataset.source_hashes(sample) != record["sources"]:
                        raise ValueError(f"Source changed for {sample} in {target}")
                    verify(target / (sample + ".npz"), record["observable"])
                    verify(target / "evaluation_only" / (sample + ".npz"), record["truth"])
            else:
                build_version(exp, cond, dataset, target)
        print(target)
    if selected is None:
        path = roster_path(exp)
        path.parent.mkdir(exist_ok=True)
        save(path, {"samples": roster})


def validate_clip(exp, clip):
    xy, frames, people = clip.xy, clip.frames, clip.persons
    if (
        xy.ndim != 4
        or xy.shape[-1] != 2
        or xy.dtype.kind not in "fiu"
        or frames.shape != (len(xy),)
        or frames.dtype.kind not in "iu"
        or np.any(np.diff(frames.astype(np.int64)) <= 0)
        or people.shape != (xy.shape[1],)
        or len(np.unique(people)) != len(people)
        or people.dtype.kind not in "iuUS"
    ):
        raise ValueError(f"{clip.name}: invalid coordinate, frame or track alignment")
    if not isinstance(clip.anchor, (int, np.integer)) or isinstance(clip.anchor, bool):
        raise ValueError(f"{clip.name}: expected an integer frame anchor")
    if "frame_offsets" in exp.dataset and not np.array_equal(
        frames, clip.anchor + np.asarray(frame_offsets(exp.dataset))
    ):
        raise ValueError(f"{clip.name}: unexpected native frame IDs")
    if "person_ids" in exp.dataset and list(people) != exp.dataset["person_ids"]:
        raise ValueError(f"{clip.name}: unexpected person order")
    if clip.observed is not None and (
        clip.observed.shape != xy.shape[:-1]
        or clip.observed.dtype != bool
        or np.any(clip.observed & ~observed(xy))
    ):
        raise ValueError(f"{clip.name}: incompatible observed mask")
    valid = observed(xy) if clip.observed is None else clip.observed
    if clip.occupied is not None and (
        clip.occupied.shape != people.shape
        or clip.occupied.dtype != bool
        or np.any(valid.any(axis=(0, 2)) & ~clip.occupied)
    ):
        raise ValueError(f"{clip.name}: incompatible occupied slots")
    shapes = {
        "ball_xy": (clip.ball, (len(frames), 2)),
        "boxes": (clip.boxes, (*xy.shape[:2], 4)),
        "joint_types": (clip.joint_types, xy.shape[:-1]),
    }
    for model in exp.models:
        for field in set(model["requires"]).intersection(shapes):
            value, shape = shapes[field]
            if value is None or value.shape != shape:
                raise ValueError(f"{clip.name}: {model['id']} requires aligned {field}")


def build_version(exp, cond, dataset, target):
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "version"
        (stage / "evaluation_only").mkdir(parents=True)
        records = {}
        for sample in exp.spec["samples"]:
            native = joint_names(exp.dataset)
            clip = normalize(dataset.read(sample), native)
            if clip.name != sample:
                raise ValueError(f"Dataset reader returned {clip.name} for {sample}")
            validate_clip(exp, clip)
            valid = observed(clip.xy) if clip.observed is None else clip.observed
            if "replay" in cond:
                xy, missing, offset = replay_clip(exp, cond, clip, valid)
                xy[~valid & np.isfinite(xy).all(axis=-1)] = 0
            else:
                seed = sample_seed(dataset, sample, cond["seed"])
                xy, missing, offset = perturb(
                    clip.xy, cond.get("operations", {}), seed, names=canonical_names(native), valid=valid
                )
            obs = valid & ~missing
            occupied = obs.any(axis=(0, 2)) if clip.occupied is None else clip.occupied
            path = stage / (sample + ".npz")
            extra = {
                key: getattr(clip, key)
                for key in ("joint_types", "ball", "boxes")
                if getattr(clip, key) is not None
            }
            np.savez_compressed(
                path,
                xy=xy,
                frames=clip.frames,
                persons=clip.persons,
                anchor=clip.anchor,
                observed=obs,
                occupied=occupied,
                **extra,
            )
            truth = stage / "evaluation_only" / path.name
            np.savez_compressed(
                truth, reference=clip.xy, reference_observed=valid, missing=missing, offset=offset
            )
            fields = [
                "human_xy",
                "frame_ids",
                "person_ids",
                "observed",
                "occupied",
                *("ball_xy" if k == "ball" else k for k in extra),
            ]
            records[sample] = dict(
                observable=digest(path), truth=digest(truth), sources=clip.sources, fields=fields
            )
        manifest = dict(request=request(exp, cond), files=records)
        manifest["identity"] = fingerprint(manifest)
        save(stage / "manifest.json", manifest)
        stage.rename(target)


def load_clip(folder, manifest, sample):
    path = folder / (sample + ".npz")
    verify(path, manifest["files"][sample]["observable"])
    with np.load(path, allow_pickle=False) as data:
        return Clip(
            sample,
            int(data["anchor"]),
            data["frames"],
            data["persons"],
            data["xy"],
            data.get("joint_types"),
            data.get("ball"),
            data.get("boxes"),
            manifest["files"][sample]["sources"],
            data["observed"],
            data["occupied"],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True, type=Path)
    prepare(Experiment.read(p.parse_args().experiment))


if __name__ == "__main__":
    main()
