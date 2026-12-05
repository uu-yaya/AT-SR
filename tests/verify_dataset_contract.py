"""Recheck official roster IDs and regenerate a nonzero mixed condition at both revisions."""

import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import yaml

from utils.experiment.config import Experiment
from utils.experiment.inputs.build import prepare, location
from utils.experiment.new_experiment import create
from utils.io import sha, bits
from utils.readers.volleyball import Volleyball

BASELINE = "2ca3b5e110bbf5dce4d17f3baa39e7a01da37f58"
SAMPLE = "3-25020"
CONDITION = dict(
    id="mixed",
    seed=42,
    operations={
        "missing": dict(mode="part", length=4, percent=20),
        "offset": dict(percent=5, torso_lengths=2, sampling="uniform", min_gap=2, frame_range=[2, 18]),
    },
)


def verify(project):
    cfg = yaml.safe_load((project / "config/datasets/volleyball_group.yaml").read_bytes())
    reader = Volleyball(SimpleNamespace(root=project, dataset=cfg, models=[]))
    archive = json.loads((project / "docs/migration/volleyball-sha256.json").read_bytes())
    rosters = {}
    for split, expected in (("official_train", 3493), ("official_test", 1337)):
        samples = reader.samples(split, None)
        videos = cfg["splits"][split]
        for kind in ("joints", "volleyball_ball_annotation"):
            registered = {
                f"{p.parent.name}-{p.stem}"
                for name in archive
                if (p := Path(name)).parts[0] == kind and int(p.parent.name) in videos
            }
            assert set(samples) == registered, (split, kind)
        assert len(samples) == expected == len(set(samples))
        rosters[split] = dict(
            videos=len(videos),
            samples=len(samples),
            ordered_ids_sha256=bits(np.frombuffer("\n".join(samples).encode(), dtype="u1")),
        )
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = create(root / "experiment", project, SAMPLE, "official_train")
        spec = yaml.safe_load(path.read_bytes())
        spec.update(recognizers=[], metrics=["coordinates"], conditions=[CONDITION])
        path.write_text(yaml.safe_dump(spec))
        exp = Experiment.read(path)
        prepare(exp)
        current = location(exp, CONDITION)
        # Load exactly the original generator from the named revision in its own interpreter.
        reference = root / "baseline"
        reference.mkdir()
        tree = subprocess.check_output(["git", "archive", BASELINE, "utils"], cwd=project)
        with tarfile.open(fileobj=io.BytesIO(tree)) as archive_tar:
            archive_tar.extractall(reference, filter="data")
        raw = reader.read(SAMPLE).xy
        np.save(root / "raw.npy", raw)
        env = dict(os.environ, PYTHONPATH=str(project))
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from utils.inputs import perturb; import numpy as np, json, sys; "
                "a,m,o=perturb(np.load('../raw.npy'),json.loads(sys.argv[1]),[42,3,25020]); "
                "np.savez('../old.npz',xy=a,missing=m,offset=o)",
                json.dumps(CONDITION["operations"]),
            ],
            cwd=reference,
            env=env,
            check=True,
        )
        with (
            np.load(root / "old.npz") as old,
            np.load(current / (SAMPLE + ".npz")) as new,
            np.load(current / "evaluation_only" / (SAMPLE + ".npz")) as truth,
        ):
            arrays = dict(xy=new["xy"], missing=truth["missing"], offset=truth["offset"])
            differences = {
                key: int(
                    np.count_nonzero(np.any(old[key] != val, axis=-1) if key == "xy" else old[key] != val)
                )
                for key, val in arrays.items()
            }
            assert not any(differences.values()) and arrays["missing"].any() and arrays["offset"].any()
            replay = dict(
                sample=SAMPLE,
                source_pose_sha256=sha(reader.source_paths(SAMPLE)["pose"]),
                raw_array_sha256=bits(raw),
                condition=CONDITION,
                baseline=BASELINE,
                generator_sha256={
                    f.name: sha(f) for f in sorted((project / "utils/experiment/inputs").glob("*.py"))
                },
                difference_points=differences,
                missing=int(arrays["missing"].sum()),
                offset=int(arrays["offset"].sum()),
                array_sha256={k: bits(v) for k, v in arrays.items()},
            )
    return dict(rosters=rosters, replay=replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    result = verify(options.project.resolve())
    with options.output.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
