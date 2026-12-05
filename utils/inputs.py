"""Build shared observable inputs once. Only preparation writes the separate scoring truth."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from filelock import FileLock

from atsr.recognizers.profiles import artifact, digest, verify
from .config import Experiment
from .io import observed, read, save
from .perturbations.missing import generate_mask
from .perturbations.offset import draw_direction, ordered_positions, person_scale
from .volleyball import Clip, Volleyball

PARTS = ([5, 7, 9], [6, 8, 10], [11, 13, 15], [12, 14, 16], [0, 1, 2, 3, 4])


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def percent(rule):
    value = rule["percent"]
    if type(value) is not int or not 0 <= value <= 100:
        raise ValueError("percent must be an integer from 0 to 100")
    return value


def perturb(raw, operations, seed):
    if set(operations) - {"missing", "offset"}:
        raise ValueError("Unknown perturbation")
    xy = np.array(raw, dtype=np.float64, copy=True)
    valid = observed(raw)
    missing = np.zeros_like(valid)
    offset = np.zeros_like(valid)
    mask_rng, pick_rng, angle_rng = np.random.SeedSequence(seed).spawn(3)
    gap = operations.get("missing")
    if gap:
        if gap["mode"] not in {"point", "part"} or set(gap) - {"mode", "percent", "length"}:
            raise ValueError("Invalid missing specification")
        length = gap.get("length", 1)
        if type(length) is not int or not 1 <= length <= 15 or (gap["mode"] == "point" and length != 1):
            raise ValueError("Invalid missing length")
        if percent(gap):
            rule = dict(mode={"point": "S", "part": "P"}[gap["mode"]], percent=gap["percent"], length=length)
            missing = generate_mask(xy[None], rule, mask_rng, PARTS)[0][0] & valid
    displacement = operations.get("offset")
    if displacement:
        allowed = {"percent", "pixels", "torso_lengths", "sampling", "weights", "min_gap", "frame_range"}
        if set(displacement) - allowed or len({"pixels", "torso_lengths"} & displacement.keys()) != 1:
            raise ValueError("Specify exactly one offset magnitude")
        mode = displacement.get("sampling", "uniform")
        if mode not in {"uniform", "weighted"} or (mode == "weighted") != ("weights" in displacement):
            raise ValueError("Weighted sampling requires joint weights")
        unit = "pixels" if "pixels" in displacement else "torso_lengths"
        magnitude = displacement[unit]
        if not np.isfinite(magnitude) or magnitude <= 0:
            raise ValueError("Offset magnitude must be positive")
        scale = person_scale(raw) if unit == "torso_lengths" else np.ones(xy.shape[1])
        lo, stop = displacement.get("frame_range", [2, len(xy) - 2])
        spacing = displacement.get("min_gap", 1)
        if (
            not all(type(i) is int for i in (lo, stop, spacing))
            or not 0 <= lo < stop <= len(xy)
            or spacing < 1
        ):
            raise ValueError("Invalid offset frame range or spacing")
        eligible = (valid & ~missing)[lo:stop] & (np.isfinite(scale) & (scale > 0))[None, :, None]
        count = math.floor(eligible.sum() * percent(displacement) / 100 + 0.5)
        selected = ordered_positions(
            eligible.transpose(1, 2, 0),
            mode,
            np.random.default_rng(pick_rng),
            displacement.get("weights"),
            count,
            spacing,
        )
        rng = np.random.default_rng(angle_rng)
        for person, joint, t in selected:
            frame = t + lo
            length = magnitude * scale[person]
            _, dx, dy, _ = draw_direction(rng, raw[frame, person, joint], [length], 1e-8)
            xy[frame, person, joint] += length * np.array([dx, dy])
            offset[frame, person, joint] = True
    xy[missing] = 0
    return xy, missing, offset


def request(exp, condition):
    if (
        set(condition) - {"id", "seed", "operations"}
        or type(condition["seed"]) is not int
        or condition["seed"] < 0
    ):
        raise ValueError("Invalid input version specification")
    return dict(
        schema=1,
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


def prepare(exp):
    raw_root = artifact(exp.root, exp.dataset, "raw_root")
    dataset = Volleyball(exp, with_boxes=(raw_root / exp.dataset["boxes_file"]).is_file())
    for cond in exp.spec["conditions"]:
        target = location(exp, cond)
        target.parent.mkdir(parents=True, exist_ok=True)
        locks = target.parent / ".locks"
        locks.mkdir(exist_ok=True)
        with FileLock(str(locks / (target.name + ".lock"))):
            if target.exists():
                manifest = check_manifest(exp, cond, target)
                for sample, record in manifest["files"].items():
                    if dataset.source_hashes(sample) != record["sources"]:
                        raise ValueError(f"Source changed for {sample} in {target}")
                    verify(target / (sample + ".npz"), record["observable"])
                    verify(target / "evaluation_only" / (sample + ".npz"), record["truth"])
            else:
                build_version(exp, cond, dataset, target)
        print(target)


def build_version(exp, cond, dataset, target):
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "version"
        (stage / "evaluation_only").mkdir(parents=True)
        records = {}
        for sample in exp.spec["samples"]:
            clip = dataset.read(sample)
            seed = [cond["seed"], *map(int, sample.split("-"))]
            xy, missing, offset = perturb(clip.xy, cond.get("operations", {}), seed)
            path = stage / (sample + ".npz")
            extra = {} if clip.boxes is None else {"boxes": clip.boxes}
            np.savez_compressed(
                path,
                xy=xy,
                frames=clip.frames,
                persons=clip.persons,
                joint_types=clip.joint_types,
                ball=clip.ball,
                **extra,
            )
            truth = stage / "evaluation_only" / path.name
            np.savez_compressed(truth, reference=clip.xy, missing=missing, offset=offset)
            records[sample] = dict(observable=digest(path), truth=digest(truth), sources=clip.sources)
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
            int(sample.split("-")[1]),
            data["frames"],
            data["persons"],
            data["xy"],
            data["joint_types"],
            data["ball"],
            data.get("boxes"),
            manifest["files"][sample]["sources"],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True, type=Path)
    prepare(Experiment.read(p.parse_args().experiment))


if __name__ == "__main__":
    main()
