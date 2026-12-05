"""Label-blind prediction. Repair once per shared version, then select each model's native frames."""

from importlib.resources import files as package_files
import platform

import numpy as np
import torch

from atsr.access import install_blind_guard
from atsr.recognizers.profiles import artifact, digest, resource
from atsr.recognizers.registry import RECOGNIZERS
from .io import bits, now, observed, save
from .config import Experiment
from .volleyball import indices
from .inputs import check_manifest, load_clip, location
import re
import yaml


class Recognizer:
    def __init__(self, exp, spec):
        self.spec = spec
        self.source = artifact(exp.root, spec, "weight")
        self.adapter = RECOGNIZERS[spec["adapter"]](exp.root, spec)
        self.device = self.adapter.device
        self.class_indices = indices(spec["classes"], exp.dataset["classes"])

    def select(self, clip):
        times = clip.select(self.spec)
        self.adapter.check_frames(clip.frames, clip.frames[times])
        return times, indices(clip.persons, self.adapter.person_ids)

    def predict(self, clip, xy, remaining, times, people):
        crop = xy[times][:, people]
        ball = clip.ball[times]
        mask = remaining[times][:, people] if remaining is not None else None
        inputs_needed = self.spec["requires"]
        if "boxes" in inputs_needed and clip.boxes is None:
            raise ValueError("The shared input lacks aligned COMPOSER person boxes")
        scores, inputs = self.adapter.predict(
            crop,
            ball,
            remaining=mask,
            joint_types=clip.joint_types[times][:, people] if "joint_types" in inputs_needed else None,
            boxes=clip.boxes[times][:, people] if "boxes" in inputs_needed else None,
        )
        return scores[self.class_indices], dict(zip(self.spec["features"], inputs, strict=True))


def coordinate_stages(exp, clip):
    raw = clip.xy
    obs = observed(raw)
    occupied = obs.any(axis=(0, 2))
    arrays = dict(input=raw, observed=obs, occupied=occupied, frames=clip.frames, persons=clip.persons)
    if not exp.uses_repair:
        arrays["remaining"] = occupied[None, :, None] & ~obs
        return arrays, {}
    result = exp.repair_window(raw, observed=obs, occupied=occupied)
    arrays.update(repaired=result.coordinates, remaining=result.M_remain, recovered=result.missing_recovered)
    return arrays, {"temporary": result.pad.temporary, "after_offsets": result.after_offsets}


def run(config, run_name, only=None):
    install_blind_guard()
    exp = Experiment.read(config, only)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name) or run_name == "inputs":
        raise ValueError("Use a distinct run name within this experiment")
    out = exp.directory / "workdir" / run_name
    out.mkdir(parents=True, exist_ok=False)
    try:
        versions = {}
        for condition in exp.spec["conditions"]:
            folder = location(exp, condition)
            versions[condition["id"]] = (folder, check_manifest(exp, condition, folder))
        models = [Recognizer(exp, spec) for spec in exp.models]
        implementation = {}
        for package, names in (
            ("utils", ("config.py", "volleyball.py", "inputs.py", "runner.py")),
            ("atsr", ("pipeline.py", "recognition.py")),
            ("atsr.recognizers", ("profiles.py", "mpgcn.py", "composer.py", "registry.py")),
        ):
            for name in names:
                implementation[package + "/" + name] = digest(package_files(package).joinpath(name))
        for package in ("atsr.pad", "atsr.sor", "atsr.ofmr", "atsr.msfe"):
            for code in package_files(package).iterdir():
                if code.name.endswith(".py"):
                    implementation[f"{package}/{code.name}"] = digest(code)
        receipt = dict(
            input_versions={
                name: dict(
                    directory=folder.name,
                    identity=m["identity"],
                    manifest_sha256=digest(folder / "manifest.json"),
                )
                for name, (folder, m) in versions.items()
            },
            config_sha256=exp.fingerprints,
            experiment=exp.spec,
            dataset=exp.dataset,
            repair=exp.repair,
            pad_parameters_sha256=digest(resource("parameters.json")),
            implementation_sha256=implementation,
            recognizers=[
                dict(
                    profile=m.spec, actual_weight_sha256=digest(m.source),
                    device=m.device, person_ids=list(m.adapter.person_ids),
                )
                for m in models
            ],
            env=dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__)),
            samples={},
            shared=[],
            started=now(),
        )
        effective = out / "effective.yaml"
        effective.write_text(
            yaml.safe_dump(
                dict(
                    experiment=exp.spec, dataset=exp.dataset, repair=exp.repair, recognizers=list(exp.models)
                ),
                sort_keys=False,
            )
        )
        rows = []
        files = {}
        for sample_id in exp.spec["samples"]:
            for version, (folder, manifest) in versions.items():
                clip = load_clip(folder, manifest, sample_id)
                receipt["samples"][sample_id] = clip.sources
                arrays, debug = coordinate_stages(exp, clip)
                case = out / sample_id / version
                case.mkdir(parents=True)
                coord_path = case / "coordinates.npz"
                np.savez_compressed(coord_path, **arrays)
                files[str(coord_path.relative_to(out))] = digest(coord_path)
                for field, values in debug.items():
                    if sample_id in exp.spec.get("debug", {}).get(field, []):
                        path = case / (field + ".npz")
                        np.savez_compressed(
                            path,
                            coordinates=values,
                            frames=clip.frames,
                            persons=clip.persons,
                            joints=np.arange(17),
                            input_identity=manifest["identity"],
                            config_sha256=exp.fingerprints["experiment"],
                        )
                        files[str(path.relative_to(out))] = digest(path)
                hashes = {arm: bits(arrays[arm]) for arm in ("input", "repaired") if arm in arrays}
                receipt["shared"].append(
                    dict(
                        sample=sample_id,
                        version=version,
                        coordinate_sha256=hashes,
                        frames=clip.frames.tolist(),
                        persons=clip.persons.tolist(),
                        repairs=int(exp.uses_repair),
                        observed=int(arrays["observed"].sum()),
                        remaining=int(arrays["remaining"].sum()),
                    )
                )
                for model in models:
                    name = model.spec["id"]
                    times, people = model.select(clip)
                    methods = exp.methods_for(model.spec)
                    for method in methods:
                        before = method == "input"
                        xy_key = "input" if before else "repaired"
                        scores, features = model.predict(
                            clip,
                            arrays[xy_key],
                            arrays["remaining"] if method == "repaired_rmfm" else None,
                            times,
                            people,
                        )
                        if exp.spec.get("keep_features", False):
                            fp = case / f"{name}_{method}.npz"
                            np.savez_compressed(fp, **features)
                            files[str(fp.relative_to(out))] = digest(fp)
                        rows.append(
                            dict(
                                sample=sample_id,
                                version=version,
                                model=name,
                                method=method,
                                frames=clip.frames[times].tolist(),
                                persons=clip.persons[people].tolist(),
                                coordinate_sha256=hashes[xy_key],
                                ball_sha256=bits(clip.ball[times]),
                                boxes_sha256=bits(clip.boxes[times][:, people])
                                if "boxes" in model.spec["requires"]
                                else None,
                                features_sha256={k: bits(v) for k, v in features.items()},
                                logits=scores.tolist(),
                                prediction=int(scores.argmax()),
                            )
                        )
        save(out / "predictions.json", dict(classes=exp.dataset["classes"], rows=rows))
        save(out / "run.json", receipt)
        (out / "run.log").write_text(f"{receipt['started']} start\n{now()} sealed {len(rows)} predictions\n")
        for name in ("predictions.json", "run.json", "effective.yaml", "run.log"):
            files[name] = digest(out / name)
        save(out / "predictions_frozen.json", dict(files=files, rows=len(rows), finished=now()))
    except Exception as exc:
        save(out / "failure.json", dict(exception=type(exc).__name__, detail=str(exc)))
        raise
    return out / "predictions_frozen.json"
