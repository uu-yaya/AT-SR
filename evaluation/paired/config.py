from dataclasses import dataclass
from pathlib import Path
import re

import yaml

from .frozen import FrozenSplit, PORTABLE_INPUTS_SHA256, verify_sample_binding

from atsr.pipeline import CONFIG_SHA256, repair_window
from atsr.recognizers.profiles import digest, verify

# Register another implementation together with its immutable configuration.
REPAIR_VERSIONS = {("AT-SR", "1.0.0"): (CONFIG_SHA256, repair_window)}


def distinct(values, name):
    if not isinstance(values, list) or not values or len(values) != len(set(values)):
        raise ValueError(f"{name} must be a nonempty list of unique values")
    return values


def frame_offsets(spec):
    start, stop = spec["frame_offsets"]
    stride = spec.get("stride", 1)
    if not all(type(v) is int for v in (start, stop, stride)) or stride < 1 or start >= stop:
        raise ValueError("Invalid half-open frame range")
    return list(range(start, stop, stride))


@dataclass(frozen=True)
class Experiment:
    root: Path
    spec: dict
    dataset: dict
    repair: dict
    models: tuple
    fingerprints: dict
    frozen: FrozenSplit | None = None

    @property
    def repair_window(self):
        return REPAIR_VERSIONS[(self.repair["name"],self.repair["version"])][1]

    def methods_for(self, model):
        return self.spec["methods"] + self.spec.get("model_controls",{}).get(model["adapter"],[])

    @classmethod
    def read(cls, filename, only=None):
        from atsr.recognizers.registry import RECOGNIZERS
        from .data import DATASETS
        path = Path(filename).resolve()
        spec = yaml.safe_load(path.read_text())
        if spec["schema"] != "atsr.experiment.v1":
            raise ValueError("Unknown experiment schema")
        fingerprints = {"experiment": digest(path)}
        def load(ref):
            f = (path.parent / ref).resolve()
            fingerprints[ref] = digest(f)
            return yaml.safe_load(f.read_text())
        dataset = load(spec["dataset"])
        repair = load(spec["repair"])
        registered = REPAIR_VERSIONS.get((repair["name"],repair["version"]))
        if registered is None:
            raise ValueError("Unregistered repair version")
        verify((path.parent/spec["repair"]).resolve(), registered[0])
        refs = distinct(spec["recognizers"], "recognizers")
        models = tuple(load(ref) for ref in refs)
        ids = distinct([m["id"] for m in models], "recognizer IDs")
        if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in ids):
            raise ValueError("Invalid recognizer ID")
        if only is not None:
            selected = distinct(list(only), "selected recognizers")
            if not set(selected) <= set(ids):
                raise ValueError("Requested recognizer is absent from this experiment")
            spec["recognizers"] = [ref for ref,m in zip(refs,models) if m["id"] in selected]
            models = tuple(m for m in models if m["id"] in selected)
        classes = distinct(dataset["classes"], "dataset classes")
        if dataset["adapter"] not in DATASETS or dataset["task"] != "group_activity":
            raise ValueError("Unregistered dataset adapter/task")
        if dataset["layout"] != repair["layout"] or dataset["units"] != repair["coordinate_units"]:
            raise ValueError("Repair and dataset coordinate contracts differ")
        frames = frame_offsets(dataset)
        if len(frames) != repair["frames"] or frames != list(range(frames[0], frames[0]+len(frames))):
            raise ValueError("Frozen repair requires contiguous original frames")
        persons = distinct(dataset["person_ids"], "track IDs")
        if sorted(persons) != list(range(len(persons))):
            raise ValueError("Unsupported Volleyball person slots")
        if (dataset["observation_policy"],dataset["occupancy_policy"]) != ("finite_nonzero_xy","any_observation_in_window"):
            raise ValueError("Unknown Volleyball observation convention")
        fields = set(distinct(dataset["fields"], "dataset fields"))
        if not {"observed","occupied","human_xy","frame_ids","person_ids"} <= fields:
            raise ValueError("Missing pose observation fields")
        for model in models:
            if (not set(model["requires"]) <= fields or not set(frame_offsets(model)) <= set(frames)
                    or model["units"] != dataset["units"] or model["layout"] != dataset["layout"]):
                raise ValueError(f"Incompatible input for {model['id']}")
            if set(distinct(model["classes"], "model classes")) != set(classes):
                raise ValueError("Model and dataset class identities differ")
            if model["adapter"] not in RECOGNIZERS:
                raise ValueError(f"Unregistered recognizer: {model['adapter']}")
        root = (path.parent / spec["project_root"]).resolve()
        split = spec["split"]
        frozen = None
        binding = dataset.get("frozen_manifests", {}).get(split)
        if binding:
            frozen = FrozenSplit(root, dataset["id"], split, binding)
            fingerprints[binding["path"]] = binding["sha256"]
            fingerprints["sample_roster"] = frozen.roster_sha256
        if spec["samples"] == "all":
            if frozen is None:
                raise ValueError("samples: all requires an ordered split roster")
            spec["samples"] = list(frozen.samples)
        samples = distinct(spec["samples"], "sample IDs")
        if frozen is not None and not set(samples) <= frozen.indices.keys():
            raise ValueError("Sample outside the selected split roster")
        videos = set(dataset["splits"][spec["split"]])
        if any(not re.fullmatch(r"[0-9]+-[0-9]+", s) or int(s.split("-")[0]) not in videos for s in samples):
            raise ValueError("Sample outside the selected split")
        if not set(distinct(spec["methods"], "methods")) <= {"input","repaired"}:
            raise ValueError("Unknown coordinate method")
        controls = spec.get("model_controls", {})
        if set(controls)-{"mpgcn_volleyball"}:
            raise ValueError("Unknown model-specific control")
        for model in models:
            arms = controls.get(model["adapter"], [])
            if arms and (arms != ["repaired_rmfm"] or not model["rmfm"] or model["adapter"] != "mpgcn_volleyball"):
                raise ValueError("Invalid recognizer-specific control")
        if not set(distinct(spec["metrics"], "metrics")) <= {"prediction_changed","top1","mpca","paired_flips"}:
            raise ValueError("Unsupported metric")
        if set(spec["metrics"]) & {"prediction_changed","paired_flips"} and set(spec["methods"]) != {"input","repaired"}:
            raise ValueError("Paired metrics require both coordinate arms")
        experiment = cls(root, spec, dataset, repair, models, fingerprints, frozen)
        distinct([v["id"] for v in spec["perturbations"]], "versions")
        for version in spec["perturbations"]:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", version["id"]):
                raise ValueError("Invalid version ID")
            if version["source"] not in {"clean","frozen","generated"}:
                raise ValueError("Unknown perturbation source")
            if version["source"] == "generated" and spec["split"] != "development":
                raise ValueError("This generator is registered for the development split")
            if version["source"] == "frozen":
                if "samples" in version:
                    if not set(samples) <= version["samples"].keys():
                        raise ValueError("Missing frozen sample binding")
                    fingerprints["portable_inputs"] = PORTABLE_INPUTS_SHA256
                    for sample in samples:
                        verify_sample_binding(experiment, version["id"], sample, version["samples"][sample]["sha256"])
                elif frozen is None or version["id"] not in frozen.versions:
                    raise ValueError(f"Unregistered frozen version in {split}: {version['id']}")
        return experiment
