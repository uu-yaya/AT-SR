"""Installed command contract at the input, prediction and scoring boundaries."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


class DatasetExperimentTests(unittest.TestCase):
    def test_coordinate_only_custom_reader(self):
        from utils.experiment.new_experiment import create

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            plugins = base / "fixture_reader-1.dist-info"
            plugins.mkdir()
            (plugins / "METADATA").write_text("Metadata-Version: 2.1\nName: fixture-reader\nVersion: 1\n")
            (plugins / "entry_points.txt").write_text(
                "[atsr.readers]\nfixture = tests.fixture_reader:Reader\n"
            )
            path = create(base / "trial", ROOT, None, "dev")
            spec = yaml.safe_load(path.read_bytes())
            self.assertNotIn("samples", spec)
            self.assertEqual([c["id"] for c in spec["conditions"]], ["original"])
            spec["conditions"].append(
                dict(
                    id="mixed",
                    seed=31,
                    operations={
                        "missing": dict(mode="point", percent=10),
                        "offset": dict(pixels=20, percent=5),
                    },
                )
            )
            spec.update(dataset="dataset.yaml", recognizers=[], metrics=["coordinates"])
            path.write_text(yaml.safe_dump(spec))
            ds = dict(
                adapter="fixture",
                layout="COCO17",
                units="pixels",
                frame_offsets=[-10, 10],
                fields=["human_xy", "frame_ids", "person_ids", "observed", "occupied"],
            )
            (path.parent / "dataset.yaml").write_text(yaml.safe_dump(ds))
            env = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join([str(base), str(ROOT)]),
                ATSR_WEIGHTS=str(base / "absent"),
                COMPOSER_WEIGHTS=str(base / "absent"),
            )

            def command(name, *args):
                completed = subprocess.run(
                    [str(Path(sys.executable).parent / name), *map(str, args)],
                    env=env,
                    cwd=base,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)

            command("atsr-inputs", "--experiment", path)
            manifest = json.loads(next(path.parent.glob("workdir/inputs/original-*/manifest.json")).read_bytes())
            reader_identity = manifest["request"]["reader"]
            self.assertEqual((reader_identity["distribution"], reader_identity["version"]), ("fixture-reader", "1"))
            self.assertEqual(len(reader_identity["sha256"]), 64)
            command("atsr-predict", "--experiment", path, "--run-name", "check")
            run = path.parent / "workdir/check"
            command("atsr-score", run)
            result = json.loads((path.parent / "results/check.json").read_bytes())
            self.assertIsNone(result["labels_sha256"])
            self.assertIsNone(result["label_provenance"])
            from utils.io import sha
            for name in ("score", "coordinates"):
                file = f"utils/experiment/scoring/{name}.py"
                self.assertEqual(result["implementation_sha256"][file], sha(ROOT / file))
            self.assertNotIn("utils/experiment/scoring/recognition.py", result["implementation_sha256"])
            self.assertEqual([r["version"] for r in result["rows"]], ["original", "mixed"])
            group = result["rows"][1]
            self.assertEqual(group["models"], {})
            self.assertEqual(set(group["coordinates"]), {"input", "repaired"})
            with (
                np.load(run / "clip_A/mixed/coordinates.npz") as coords,
                np.load(
                    next(path.parent.glob("workdir/inputs/mixed-*/evaluation_only/clip_A.npz"))
                ) as truth,
            ):
                np.testing.assert_array_equal(coords["input"][0, 0, 0], [0, 0])
                np.testing.assert_array_equal(truth["reference"][0, 0, 0], [1, 2])
                np.testing.assert_array_equal(coords["frames"], np.arange(70, 90))
                np.testing.assert_array_equal(coords["persons"], [12, 5])
                for arm, stats in group["coordinates"].items():
                    off, missing = truth["offset"], truth["missing"]
                    self.assertGreater(int(off.sum()), 0)
                    self.assertGreater(int(missing.sum()), 0)
                    self.assertEqual(stats["offset_positions"], int(off.sum()))
                    self.assertEqual(stats["missing_positions"], int(missing.sum()))
                    for measure, source in [("before", "input"), ("after", arm)]:
                        error = np.linalg.norm(coords[source][off] - truth["reference"][off], axis=-1)
                        self.assertAlmostEqual(stats[f"offset_{measure}_mean_px"], error.mean())
                    expected = 0 if arm == "input" else int((missing & coords["recovered"]).sum())
                    self.assertEqual(stats["recovered"], expected)
