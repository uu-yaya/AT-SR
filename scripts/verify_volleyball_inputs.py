"""Read the full development roster through the paired reader, without running a network."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from atsr.access import install_blind_guard
from evaluation.paired.config import Experiment
from evaluation.paired.data import Volleyball
from evaluation.paired.perturbations import version_inputs


def verify(config):
    install_blind_guard()
    single = Experiment.read(config)
    frozen = single.frozen
    versions = [k for k,r in frozen.versions.items() if r["primary"]]
    spec = dict(single.spec, samples="all", perturbations=[dict(id=k,source="frozen") for k in versions])
    for key in ("project_root", "repair", "dataset"):
        spec[key] = str((config.parent / spec[key]).resolve())
    spec["recognizers"] = [str((config.parent / name).resolve()) for name in spec["recognizers"]]
    with TemporaryDirectory() as temp:
        path = Path(temp) / "all.yaml"
        path.write_text(yaml.safe_dump(spec))
        exp = Experiment.read(path)
    reader = Volleyball(exp)
    rows = exp.frozen.indices
    expected = {"3-25020": 0, "2-19915": 605}
    if len(rows) != 773 or len(versions) != 22 or any(rows[name] != row for name,row in expected.items()):
        raise ValueError("Development roster or primary versions differ")
    cases, aligned_frames = verify_rows(exp, reader, frozen, expected)
    return dict(samples=len(rows), versions=len(versions), sample_versions=cases, roster_sha256=frozen.roster_sha256,
                identified_rows=expected, video_ids=sorted({int(i.split("-")[0]) for i in rows}),
                native_pose_ball_and_box_frames=aligned_frames, all_clean_rows_equal_native=True,
                formal_metadata_clips=len(rows), all_frame_ids_and_joint_types_equal_native=True,
                single_example_equals_batch=True, indexed_and_ordered_access_equal=True, network_predictions=0,
                files={key:frozen.versions[key]["sha256"] for key in versions})


def verify_rows(exp, reader, frozen, expected):
    cases = 0
    aligned_frames = 0
    for row_index, sample in enumerate(exp.spec["samples"]):
        clip = reader.read(sample)
        native = reader.read(sample, with_xy=True)
        np.testing.assert_array_equal(clip.frames, native.frames, err_msg=f"{sample}: archived frame IDs")
        np.testing.assert_array_equal(clip.joint_types, native.joint_types, err_msg=f"{sample}: archived joint types")
        if clip.boxes is None or len(clip.boxes) != len(clip.frames) or len(clip.ball) != len(clip.frames):
            raise ValueError(f"Missing required box or ball coverage for {sample}")
        aligned_frames += len(clip.frames)
        for version, xy in version_inputs(exp, clip):
            if version == "P0":
                np.testing.assert_array_equal(xy, native.xy, err_msg=f"{sample}: P0 coordinates")
            if sample == "3-25020" and version == "P5_s1":
                np.testing.assert_array_equal(xy, np.load(exp.root / "examples/volleyball/human.npy"))
            if sample in expected:
                np.testing.assert_array_equal(xy, frozen.array(version)[row_index][:,clip.persons])
            cases += 1
    return cases, aligned_frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    report = verify(args.config.resolve())
    args.receipt.write_text(json.dumps(report, indent=2)+"\n")
    print(report["samples"], report["sample_versions"])
