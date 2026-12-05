"""Prepare COMPOSER's original-split input statistics without training or reading labels."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace

import numpy as np
import yaml

DATASET_SHA = "048b35a072a19f21012fb05955c8644328dbeb73ebd3296dcab4a7c933802c50"
STAGE1_SHA = "4b8d87092d720ce9b970fbc5d91387bf644dd8c9f9cbc0f6e3f53360974a6413"


def verified(path, digest):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Unexpected author source: {path}")
    return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    opts = parser.parse_args()
    source, raw, output = (p.resolve() for p in (opts.source, opts.raw, opts.output))
    impl = source / "datasets/volleyball.py"
    verified(impl, DATASET_SHA)
    spec = importlib.util.spec_from_file_location("official_volleyball_stats", impl)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the verified dataset module: {impl}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = SimpleNamespace(**yaml.safe_load(verified(source / "configs/volleyball_stage_1.yml", STAGE1_SHA)))
    dataset = yaml.safe_load((opts.project.resolve()/"config/datasets/volleyball_group.yaml").read_bytes())
    videos = dataset["splits"]["official_train"]
    clips = [p for v in videos for p in sorted((raw/"joints"/str(v)).glob("*.pickle"), key=lambda p: int(p.stem))]
    if len(clips) != 3493:
        raise ValueError("Incomplete official training pose roster")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    random.seed(opts.seed)
    np.random.seed(opts.seed)
    groups = ("original", "horizontal_flip", "horizontal_move", "vertical_move", "agent_dropout")
    moments: dict[str, tuple[np.longdouble, np.longdouble]] = {}
    count = 0
    roster = [f"{p.parent.name}-{p.stem}" for p in clips]
    old_cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as temp:
        os.chdir(temp)
        try:
            # Per-clip counts are constant after the author's padding. Pool population moments.
            for group in groups:
                for start in range(0, len(clips), 64):
                    batch = clips[start:start+64]
                    reader = module.Volleyball.__new__(module.Volleyball)
                    reader.args, reader.split = cfg, "train"
                    reader.clip_joints_paths = batch
                    reader.clip_ball_paths = [raw/"volleyball_ball_annotation"/p.parent.name/(p.stem+".txt") for p in batch]
                    for name, mask in zip(groups[1:], ("horizontal_flip_mask", "horizontal_mask", "vertical_mask", "agent_dropout_mask")):
                        setattr(reader, mask, [name == group] * len(batch))
                        attr = name + ("_augment_randomness" if name == "agent_dropout" else "_augment_joint_randomness")
                        setattr(reader, attr, {})
                    reader.collect_standardization_stats()
                    size = len(batch)
                    for key, value in reader.stats.items():
                        if not key.endswith("_mean"):
                            continue
                        channel = key[:-5]
                        mean, std = np.longdouble(value), np.longdouble(reader.stats[channel+"_std"])
                        old_mean, m2 = moments.get(channel, (0, 0))
                        delta = mean - old_mean
                        moments[channel] = (old_mean + delta * size / (count + size),
                                            m2 + size * std**2 + delta**2 * count * size / (count+size))
                    count += size
                print(group, count, flush=True)
        finally:
            os.chdir(old_cwd)
    stats = {}
    for channel, (mean, m2) in sorted(moments.items()):
        stats[channel+"_mean"] = float(mean)
        stats[channel+"_std"] = float(np.sqrt(m2/count))
    record = dict(stats=stats, clips=len(clips), versions=count, seed=opts.seed,
                  video_ids=videos, dataset_source_sha256=DATASET_SHA, stage1_sha256=STAGE1_SHA,
                  roster_sha256=hashlib.sha256(("\n".join(roster)+"\n").encode()).hexdigest(),
                  groups=groups, order="author video order, numeric clip order", shard_size=64)
    with output.open("x") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
