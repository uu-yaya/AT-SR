"""通过封存评分入口检验论文坐标指标，样例无需模型权重。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import yaml

from utils.experiment.scoring.score import score
from utils.io import bits, read, save, sha


def example():
    ref = np.zeros((20, 3, 17, 2))
    valid = np.zeros(ref.shape[:-1], bool)
    valid[:, :2] = True
    ref[:, :2, :, 1] = 10
    ref[:, 0, 11:13, 1] = 35
    ref[:, 1, 11:13, 1] = 60
    off, miss = np.zeros_like(valid), np.zeros_like(valid)
    off[7, :2, 9] = True
    miss[5, 0, :3] = True
    raw = ref.copy()
    raw[off, 0] += 5
    raw[miss] = 0
    final = raw.copy()
    recovered = miss.copy()
    recovered[5, 0, 2] = False
    final[recovered] = ref[recovered] + [[2.5, 0], [7.5, 0]]
    for t, joint, delta in ((0, 0, (1.1e-6, 0)), (4, 1, (1e-6, 0)),
                            (8, 2, (0.9e-6, 0)), (19, 3, (0.8e-6, 0.8e-6))):
        final[t, 0, joint] += delta
    final[:, 2] = 99  # 空槽位不进入 UMR
    return ref, valid, off, miss, raw, final, recovered


def seal(directory, draws):
    work = Path(directory) / "workdir"
    run = work / "example"
    run.mkdir(parents=True)
    spec = dict(conditions=[], samples=["clip"], split="dev", metrics=["coordinates"],
                methods=["input", "repaired"])
    dataset = dict(layout="COCO17", frame_offsets=[-10, 10])
    setup = dict(dataset=dataset, experiment=spec, repair={}, recognizers=[], shared=[], input_versions={})
    files = {}
    for draw, arrays in enumerate(draws, start=1):
        ref, valid, offset, missing, raw, final, recovered = arrays
        version = f"offset_s{draw}"
        condition = dict(id=version, draw=draw)
        spec["conditions"].append(condition)
        folder = work / "inputs" / version
        truth = folder / "evaluation_only/clip.npz"
        truth.parent.mkdir(parents=True)
        np.savez(truth, reference=ref, reference_observed=valid, offset=offset, missing=missing)
        ids = dict(frames=np.arange(20), persons=np.array([3, 7, 9]))
        observable = folder / "clip.npz"
        np.savez(observable, xy=raw, anchor=10, **ids)
        manifest = dict(files=dict(clip=dict(truth=sha(truth), observable=sha(observable))),
                        identity=version, request=dict(schema=3, condition=condition, dataset=dataset,
                                                       samples=["clip"], split="dev"))
        save(folder / "manifest.json", manifest)
        setup["input_versions"][version] = dict(directory=version, identity=version,
                                                manifest_sha256=sha(folder / "manifest.json"))
        coords = run / "clip" / version / "coordinates.npz"
        coords.parent.mkdir(parents=True)
        np.savez(coords, input=raw, repaired=final, recovered=recovered, observed=valid & ~missing, **ids)
        files[str(coords.relative_to(run))] = sha(coords)
        setup["shared"].append(dict(sample="clip", version=version, anchor=10,
                                    coordinate_sha256=dict(input=bits(raw), repaired=bits(final)),
                                    **{k: v.tolist() for k, v in ids.items()}))
    save(run / "run.json", setup)
    save(run / "predictions.json", dict(classes=[], rows=[]))
    (run / "run.log").write_text("sealed fixture\n")
    (run / "effective.yaml").write_text(yaml.safe_dump(dict(experiment=spec, dataset=dataset, repair={}, recognizers=[])))
    for name in ("run.json", "predictions.json", "effective.yaml", "run.log"):
        files[name] = sha(run / name)
    save(run / "predictions_frozen.json", dict(files=files, rows=0))
    return run


class CoordinateScoringTests(unittest.TestCase):
    def reports(self, *draws):
        with TemporaryDirectory() as directory:
            return read(score(seal(directory, draws)))["rows"]

    def test_full_window_and_per_player_means(self):
        row, = self.reports(example())
        result = row["coordinates"]["repaired"]
        details = result["metric_details"]
        self.assertEqual((details["umr"]["numerator"], details["umr"]["denominator"]), (2, 675))
        self.assertEqual(result["umr"], 2 / 675)
        self.assertEqual(result["background_changed"], 4)
        self.assertEqual(result["offset_after_mean_px"], 5)
        self.assertAlmostEqual(result["nme_off"], 0.15)
        self.assertAlmostEqual(result["nme_miss"], 0.2)
        self.assertEqual(details["nme_off"]["denominator"], 2)
        self.assertEqual(result["recovery_rate"], 2 / 3)
        self.assertEqual(details["nme_miss"]["denominator"], 2)
        self.assertEqual([s["scale_px"] for s in result["reference_scales"]["clip"]], [25, 50, None])
        self.assertEqual([s["person"] for s in result["reference_scales"]["clip"]], [3, 7, 9])
        baseline = row["coordinates"]["input"]
        self.assertIsNone(baseline["nme_miss"])
        self.assertEqual(baseline["metric_details"]["nme_miss"]["denominator"], 0)
        self.assertAlmostEqual(baseline["nme_off"], 0.15)
        self.assertEqual(baseline["umr"], 0)

    def test_integer_reference_uses_pixel_midpoints_before_normalization(self):
        ref, valid, offset, missing, raw, final, recovered = example()
        ref[:, 0, 11:13, 1] = 160
        row, = self.reports((ref.astype(np.uint8), valid, offset, missing, raw, final, recovered))
        repaired = row["coordinates"]["repaired"]
        self.assertEqual(repaired["reference_scales"]["clip"][0]["scale_px"], 150)
        self.assertAlmostEqual(repaired["nme_off"], (5 / 150 + 5 / 50) / 2)

    def test_unsigned_pixel_difference_has_its_geometric_magnitude(self):
        ref, valid, offset, missing, raw, final, recovered = example()
        ref[..., 0] = 100
        raw[..., 0] = 100
        raw[offset, 0] = 95
        row, = self.reports((ref.astype(np.uint8), valid, offset, missing, raw.astype(np.uint8),
                             raw.astype(np.uint8), recovered))
        baseline = row["coordinates"]["input"]
        self.assertEqual(baseline["offset_before_mean_px"], 5)
        self.assertEqual(baseline["offset_after_mean_px"], 5)
        self.assertAlmostEqual(baseline["nme_off"], 0.15)

    def test_invalid_scale_only_affects_target_metric_and_draw(self):
        first, second = example(), example()
        second[1][:, 1, 5] = False
        rows = self.reports(first, second)
        self.assertEqual([r["draw"] for r in rows], [1, 2])
        self.assertAlmostEqual(rows[0]["coordinates"]["repaired"]["nme_off"], 0.15)
        result = rows[1]["coordinates"]["repaired"]
        d = result["metric_details"]["nme_off"]
        self.assertIsNone(result["nme_off"])
        self.assertEqual((d["invalid_scale_points"], d["denominator"]), (1, 2))
        self.assertIn("invalid_reference_scale", d["reasons"])
        self.assertAlmostEqual(result["nme_miss"], 0.2)

    def test_empty_sets_and_nonfinite_recovered(self):
        empty = example()
        empty[1][:] = empty[2][:] = empty[3][:] = False
        bad = example()
        bad[5][5, 0, 0, 0] = np.nan
        bad[5][7, 0, 9, 0] = np.nan
        rows = self.reports(empty, bad)
        result = rows[0]["coordinates"]["repaired"]
        for key in ("umr", "nme_off", "nme_miss"):
            self.assertIsNone(result[key])
            self.assertEqual(result["metric_details"][key]["denominator"], 0)
        result = rows[1]["coordinates"]["repaired"]
        self.assertAlmostEqual(result["nme_miss"], 0.3)
        self.assertEqual(result["finite_recovery_rate"], 1/3)
        self.assertEqual(result["nonfinite_recovered"], 1)
        self.assertIsNone(result["nme_off"])
        self.assertEqual(result["metric_details"]["nme_off"]["nonfinite_error_points"], 1)
        self.assertIsNone(result["offset_after_mean_px"])

    def test_rescore_preserves_original_and_records_digest(self):
        with TemporaryDirectory() as directory:
            run = seal(directory, [example()])
            first = score(run)
            original_hash = sha(first)
            with self.assertRaises(FileExistsError):
                score(run)
            second = score(run, rescore=True)
            self.assertNotEqual(first, second)
            self.assertEqual(sha(first), original_hash)
            self.assertEqual(read(second)["rescore_of"]["sha256"], original_hash)
            self.assertEqual(read(second)["seal_sha256"], sha(run / "predictions_frozen.json"))
