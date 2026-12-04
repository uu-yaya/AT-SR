import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from atsr.pipeline import CONFIG_SHA256, repair_window
from evaluation.io import bits
from evaluation.paired.config import Experiment, REPAIR_VERSIONS
from evaluation.paired.data import Clip, indices
from evaluation.paired.perturbations import version_inputs
from evaluation.paired.runner import run
from evaluation.paired.score import score

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT/"experiments/volleyball_cross_model/experiment.yaml"


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.spec = yaml.safe_load(EXAMPLE.read_bytes())
        for field in ("dataset","repair","project_root"):
            self.spec[field] = str((EXAMPLE.parent/self.spec[field]).resolve())
        self.spec["recognizers"] = [str((EXAMPLE.parent/ref).resolve()) for ref in self.spec["recognizers"]]

    def save(self, spec=None):
        path = self.folder/"experiment.yaml"
        path.write_text(yaml.safe_dump(spec or self.spec))
        return path

    def test_one_or_both_models_selected_by_list_only(self):
        for ids in ([0],[1],[1,0]):
            spec = dict(self.spec,recognizers=[self.spec["recognizers"][i] for i in ids])
            exp = Experiment.read(self.save(spec))
            self.assertEqual([m["id"] for m in exp.models],
                             [["mpgcn_epoch50","composer_original"][i] for i in ids])
            for model in exp.models:
                self.assertEqual("repaired_rmfm" in exp.methods_for(model),model["adapter"]=="mpgcn_volleyball")

    def test_invalid_configs_rejected_before_prediction(self):
        for field,value in (("classes",["other"]),("fields",["human_xy"]),("frame_offsets",[-9,10])):
            with self.subTest(field=field):
                data = yaml.safe_load(Path(self.spec["dataset"]).read_bytes())
                data[field] = value
                path = self.folder/"dataset.yaml"
                path.write_text(yaml.safe_dump(data))
                with self.assertRaises(ValueError):
                    Experiment.read(self.save(dict(self.spec,dataset=str(path))))
        with self.assertRaises(ValueError):
            Experiment.read(self.save(dict(self.spec,samples=["4-25020"])))
        cfg = yaml.safe_load(Path(self.spec["repair"]).read_bytes())
        cfg["gate"]["threshold"] = 0
        path = self.folder/"repair.yaml"
        path.write_text(yaml.safe_dump(cfg))
        with self.assertRaises(ValueError):
            Experiment.read(self.save(dict(self.spec,repair=str(path))))

    def test_inline_frozen_sample_cannot_claim_another_version(self):
        # The shipped slice has valid bytes and digest for development/P5_s1.
        sample = self.spec["perturbations"][1]["samples"]
        for version in ("P6_s1", "P5_s2", "unknown"):
            with self.subTest(version=version):
                spec = dict(self.spec, perturbations=[dict(id=version, source="frozen", samples=sample)])
                with self.assertRaisesRegex(ValueError, "frozen|Frozen"):
                    exp = Experiment.read(self.save(spec))
                    list(version_inputs(exp, self.clip()))

    def test_known_portable_slice_rejects_wrong_identity_at_config_load(self):
        binding = self.spec["perturbations"][1]["samples"]["3-25020"]
        for version, sample in (("P6_s1", "3-25020"), ("P5_s1", "2-19915")):
            with self.subTest(version=version, sample=sample):
                spec = dict(self.spec, samples=[sample], perturbations=[
                    dict(id=version, source="frozen", samples={sample: binding})])
                with self.assertRaisesRegex(ValueError, "Frozen sample identity"):
                    Experiment.read(self.save(spec))

    def test_dataset_copy_cannot_relabel_published_slice(self):
        data = yaml.safe_load(Path(self.spec["dataset"]).read_bytes())
        record = self.spec["perturbations"][1]["samples"]["3-25020"]
        data["frozen_manifests"]["development"]["sample_files"] = {
            record["sha256"]: dict(version="P6_s1", sample="3-25020")}
        cfg = self.folder / "dataset.yaml"
        cfg.write_text(yaml.safe_dump(data))
        spec = dict(self.spec, dataset=str(cfg), perturbations=[
            dict(self.spec["perturbations"][1], id="P6_s1")])
        with self.assertRaisesRegex(ValueError, "Frozen sample identity"):
            exp = Experiment.read(self.save(spec))
            list(version_inputs(exp, self.clip()))

    def test_portable_example_with_legacy_dataset_does_not_need_batch(self):
        data = yaml.safe_load(Path(self.spec["dataset"]).read_bytes())
        # Only publishable inputs exist in this project; no batch .npy is present.
        for name in ("examples/volleyball/human.npy", "data/volleyball/splits/development.json",
                     "data/volleyball/frozen_inputs/development/manifest.json"):
            target = self.folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(ROOT / name)
        cfg = self.folder / "legacy_dataset.yaml"
        spec = dict(self.spec, project_root=str(self.folder), dataset=str(cfg),
                    perturbations=[self.spec["perturbations"][1]])
        for use_manifest in (True, False):
            with self.subTest(use_manifest=use_manifest):
                if not use_manifest:
                    del data["frozen_manifests"]
                cfg.write_text(yaml.safe_dump(data))
                exp = Experiment.read(self.save(spec))
                [(version, xy)] = version_inputs(exp, self.clip())
                self.assertEqual(version, "P5_s1")
                np.testing.assert_array_equal(xy, np.load(self.folder / "examples/volleyball/human.npy"))
                unknown = dict(self.spec["perturbations"][1], id="P6_s1")
                with self.assertRaisesRegex(ValueError, "Frozen sample identity"):
                    Experiment.read(self.save(dict(spec, perturbations=[unknown])))

    def test_absolute_frame_and_person_ids(self):
        self.assertEqual(indices([12,14,11,13],[11,12,13]).tolist(),[2,0,3])
        self.assertEqual(indices([2,0,1],[0,1,2]).tolist(),[1,2,0])
        for src,req in (([1,2],[3]),([1,1],[1]),([1,2],[1,1])):
            with self.assertRaises(ValueError):
                indices(src,req)
        clip = self.clip()
        for model in Experiment.read(self.save()).models:
            frames = clip.frames[clip.select(model)].tolist()
            self.assertEqual(frames,list(range(25010,25030)) if model["adapter"]=="mpgcn_volleyball" else list(range(25015,25025)))

    def clip(self):
        xy = np.load(ROOT/"examples/volleyball/development_clean.npy")[0]
        return Clip("3-25020",25020,np.arange(25010,25030),np.arange(12),xy,
                    np.zeros(xy.shape[:-1]),np.zeros((20,2)),np.zeros((20,12,4)),{})

    def test_related_generated_conditions_share_one_draw(self):
        from experiments.f1.sampling import draw_shared
        ex = Experiment.read(self.save(dict(self.spec,perturbations=[
            {"id":v,"source":"generated"} for v in ("P5_s1","P7_s1")])))
        clip = self.clip()
        with patch("evaluation.paired.perturbations.draw_shared",wraps=draw_shared) as gen:
            values = dict(version_inputs(ex,clip))
            self.assertEqual(gen.call_count,1)
        self.assertFalse(np.array_equal(values["P5_s1"],values["P7_s1"]))
        np.testing.assert_array_equal((values["P5_s1"]==0).all(-1),(values["P7_s1"]==0).all(-1))
        for key, observed in version_inputs(ex,clip):
            np.testing.assert_array_equal(values[key],observed)

    def test_shared_repair_and_scoring_freeze(self):
        class SmallRecognizer:
            def __init__(self, exp, spec):
                self.spec,self.device,self.source = spec,"cpu",EXAMPLE
            def select(self, clip):
                return clip.select(self.spec),np.arange(12)
            def predict(self, clip, xy, mask, frames, persons):
                return np.arange(8,dtype=np.float32),{"xy":xy[frames]}
        chosen = dict(self.spec,perturbations=[{"id":"P0","source":"clean"}])
        cfg = self.save(chosen)
        out = self.folder/"run"
        repair = Mock(wraps=repair_window)
        clip = self.clip()
        source = bits(clip.xy)
        reader = Mock()
        with (patch("evaluation.paired.runner.install_blind_guard"),patch.dict("evaluation.paired.runner.DATASETS",{"volleyball_hrnet":reader}),
              patch("evaluation.paired.runner.Recognizer",SmallRecognizer),
              patch.dict(REPAIR_VERSIONS,{("AT-SR","1.0.0"):(CONFIG_SHA256,repair)})):
            reader.return_value.read.return_value = clip
            run(cfg,out)
            self.assertEqual(repair.call_count,1)
            reader.return_value.read.assert_called_once_with(clip.name)
        self.assertEqual(bits(clip.xy),source)
        records = json.loads((out/"predictions.json").read_bytes())["rows"]
        self.assertEqual(len(records),5)
        for arm in ("input","repaired"):
            self.assertEqual(len({r["coordinate_sha256"] for r in records if r["method"]==arm}),1)
        labels = ROOT/"examples/volleyball/evaluation_only/development_labels.csv"
        result = json.loads(score(out,labels).read_bytes())
        self.assertIsNone(result["rows"][0]["methods"]["repaired"]["mpca_pct"])
        (out/"predictions.json").write_text("[]")
        with self.assertRaises(ValueError):
            score(out,labels)
