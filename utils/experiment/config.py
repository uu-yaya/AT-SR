from dataclasses import dataclass
from pathlib import Path
import re

import yaml


from utils.readers.clip import frame_offsets
from utils.readers.registry import checked_samples, reader_type
from utils.readers.anatomy import COCO, TORSO, joint_names, require_joints
from atsr.pipeline import CONFIG_SHA256, repair_window
from atsr.recognizers.profiles import digest, verify

# Register another implementation together with its immutable configuration.
REPAIR_VERSIONS = {("AT-SR", "1.0.0"): (CONFIG_SHA256, repair_window)}


def distinct(values, name, *, allow_empty=False):
    if not isinstance(values, list) or (not allow_empty and not values) or len(values) != len(set(values)):
        raise ValueError(f"{name} must be a nonempty list of unique values")
    return values


def prediction_comparisons(spec, models, only=None):
    paired_metrics = set(spec["metrics"]) & {"paired_flips", "prediction_changed"}
    declared = spec.get("comparisons")
    if declared is None and not paired_metrics:
        return {}
    if declared is not None and (not isinstance(declared, dict) or
                                 set(declared) - {m["id"] for m in models}):
        raise ValueError(f"Unknown recognizer in comparisons: {declared}")
    result = {}
    for model in models:
        name = model["id"]
        if only is not None and name not in only:
            continue
        methods = spec["methods"] + spec.get("model_controls", {}).get(model["adapter"], [])
        default = "repaired_rmfm" if model["adapter"] == "mpgcn_volleyball" else "repaired"
        choices = ([dict(baseline="input", candidate=default)] if declared is None
                   else declared.get(name, []))
        if not isinstance(choices, list):
            raise ValueError(f"{name}: expected a list of prediction comparisons")
        seen = set()
        for pair in choices:
            if not isinstance(pair, dict) or set(pair) != {"baseline", "candidate"}:
                raise ValueError(f"{name}: a comparison requires baseline and candidate")
            arms = pair["baseline"], pair["candidate"]
            if (not all(isinstance(a, str) and a in methods for a in arms)
                    or arms[0] == arms[1] or arms in seen):
                raise ValueError(f"{name}: invalid or unavailable comparison {arms}, available {methods}")
            seen.add(arms)
        result[name] = choices
    if paired_metrics:
        missing_pairs = [name for name, pairs in result.items() if not pairs]
        if missing_pairs:
            raise ValueError(f"Selected recognizers missing a prediction comparison: {missing_pairs}")
    return result


@dataclass(frozen=True)
class Experiment:
    root: Path
    spec: dict
    dataset: dict
    repair: dict
    models: tuple
    fingerprints: dict
    directory: Path

    @property
    def repair_window(self):
        return REPAIR_VERSIONS[(self.repair["name"], self.repair["version"])][1]

    @property
    def uses_repair(self):
        return "repaired" in self.spec["methods"] or any(
            self.spec.get("model_controls", {}).get(model["adapter"]) for model in self.models
        )

    def methods_for(self, model):
        return self.spec["methods"] + self.spec.get("model_controls", {}).get(model["adapter"], [])

    @classmethod
    def read(cls, filename, only=None):
        from atsr.recognizers.registry import RECOGNIZERS

        path = Path(filename).resolve()
        spec = yaml.safe_load(path.read_text())
        if spec["schema"] != "atsr.experiment.v2":
            raise ValueError("Unknown experiment schema")
        fingerprints = {"experiment": digest(path)}

        def load(ref):
            f = (path.parent / ref).resolve()
            fingerprints[ref] = digest(f)
            return yaml.safe_load(f.read_text())

        dataset = load(spec["dataset"])
        repair = load(spec["repair"])
        registered = REPAIR_VERSIONS.get((repair["name"], repair["version"]))
        if registered is None:
            raise ValueError("Unregistered repair version")
        verify((path.parent / spec["repair"]).resolve(), registered[0])
        refs = distinct(spec["recognizers"], "recognizers", allow_empty=True)
        models = tuple(load(ref) for ref in refs)
        ids = distinct([m["id"] for m in models], "recognizer IDs", allow_empty=True)
        if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in ids):
            raise ValueError("Invalid recognizer ID")
        comparisons = prediction_comparisons(spec, models, only)
        if only is not None:
            selected = distinct(list(only), "selected recognizers")
            if not set(selected) <= set(ids):
                raise ValueError("Requested recognizer is absent from this experiment")
            spec["recognizers"] = [ref for ref, m in zip(refs, models) if m["id"] in selected]
            models = tuple(m for m in models if m["id"] in selected)
        if comparisons:
            spec["comparisons"] = {m["id"]: comparisons[m["id"]] for m in models}
        reader = reader_type(dataset["adapter"])
        if hasattr(reader, "validate_config"):
            reader.validate_config(dataset)
        classes = distinct(dataset.get("classes", []), "dataset classes", allow_empty=True)
        frames = frame_offsets(dataset)
        names = joint_names(dataset)
        if dataset["units"] != "pixels" and (
            "coordinates" in spec["metrics"]
            or any("pixels" in c.get("operations", {}).get("offset", {}) for c in spec["conditions"])
        ):
            raise ValueError("Pixel offsets and coordinate error metrics require pixel coordinates")
        from .inputs.pairing import validate_groups
        validate_groups(spec, dataset, names)
        for condition in spec["conditions"]:
            ops = condition.get("operations", {})
            if ops.get("missing", {}).get("mode") == "part":
                require_joints(names, COCO, condition["id"] + " part missing")
            if "torso_lengths" in ops.get("offset", {}):
                require_joints(names, TORSO, condition["id"] + " torso offset")
        needs_repair = "repaired" in spec["methods"] or any(
            spec.get("model_controls", {}).get(m["adapter"]) for m in models
        )
        if needs_repair:
            require_joints(names, COCO, "AT-SR")
            if (
                len(names) != 17
                or dataset["units"] != repair["coordinate_units"]
                or len(frames) != repair["frames"]
                or frames != list(range(frames[0], frames[0] + len(frames)))
            ):
                raise ValueError("Frozen AT-SR requires 20 contiguous frames, COCO17 and pixel coordinates")
        fields = set(distinct(dataset["fields"], "dataset fields"))
        if not {"observed", "occupied", "human_xy", "frame_ids", "person_ids"} <= fields:
            raise ValueError("Missing pose observation fields")
        for model in models:
            missing = set(model["requires"]) - fields
            if missing:
                raise ValueError(f"{model['id']} requires missing fields: {sorted(missing)}")
            if (
                not set(frame_offsets(model)) <= set(frames)
                or model["units"] != dataset["units"]
                or model["layout"] != ("COCO17" if set(names) == set(COCO) else dataset.get("layout"))
            ):
                raise ValueError(f"Incompatible input for {model['id']}")
            if set(distinct(model["classes"], "model classes")) != set(classes):
                raise ValueError("Model and dataset class identities differ")
            if model["adapter"] not in RECOGNIZERS:
                raise ValueError(f"Unregistered recognizer: {model['adapter']}")
        root = (path.parent / spec["project_root"]).resolve()
        samples = checked_samples(spec["samples"]) if "samples" in spec else None
        if samples is not None and hasattr(reader, "validate_ids"):
            reader.validate_ids(dataset, spec["split"], samples)
        if not models and spec["metrics"] != ["coordinates"]:
            raise ValueError("Without recognizers the available metric is coordinates")
        if not set(distinct(spec["methods"], "methods")) <= {"input", "repaired"}:
            raise ValueError("Unknown coordinate method")
        controls = spec.get("model_controls", {})
        if set(controls) - {"mpgcn_volleyball"}:
            raise ValueError("Unknown model-specific control")
        for model in models:
            arms = controls.get(model["adapter"], [])
            if arms and (
                arms != ["repaired_rmfm"] or not model["rmfm"] or model["adapter"] != "mpgcn_volleyball"
            ):
                raise ValueError("Invalid recognizer-specific control")
        if not set(distinct(spec["metrics"], "metrics")) <= {
            "prediction_changed",
            "top1",
            "mpca",
            "paired_flips",
            "confusion",
            "coordinates",
        }:
            raise ValueError("Unsupported metric")
        versions = distinct([v["id"] for v in spec["conditions"]], "condition IDs")
        for name in versions:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError("Unsafe condition name")
        for name, names in spec.get("debug", {}).items():
            if (
                name not in {"temporary", "after_offsets"}
                or not isinstance(names, list)
                or (samples is not None and not set(names) <= set(samples))
            ):
                raise ValueError("Invalid debug stage or sample selection")
        exp = cls(root, spec, dataset, repair, models, fingerprints, path.parent)
        if any(spec.get("debug", {}).values()) and not exp.uses_repair:
            raise ValueError("Debug repair stages require a repaired arm")
        return exp
