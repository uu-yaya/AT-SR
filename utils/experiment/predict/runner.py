"""盲预测：每个共享输入版本只修复一次，再为各模型选取原生时间窗口。"""

from importlib.resources import files as package_files
import platform

import numpy as np
import torch

from atsr.terminal import current
from utils.readers.anatomy import canonical_names, joint_names
from atsr.access import install_blind_guard
from atsr.recognizers.profiles import digest, resource
from .predict import Recognizer
from .skeletons import coordinate_stages
from utils.io import bits, now, save
from ..config import Experiment
from ..inputs.build import load_clip, prepared_versions, resolve_prepared_samples
import re
import yaml


def run(config, run_name, only=None):
    install_blind_guard()
    trace = current.get()
    if trace:
        trace.event("加载配置", config)
    exp = Experiment.read(config, only)
    if trace:
        trace.configuration(exp)
    resolve_prepared_samples(exp)
    if trace:
        trace.event("样本清单", f"已绑定 {len(exp.spec['samples'])} 个片段")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name) or run_name == "inputs":
        raise ValueError("Use a distinct run name within this experiment")
    out = exp.directory / "workdir" / run_name
    out.mkdir(parents=True, exist_ok=False)
    try:
        versions = prepared_versions(exp)
        for version, (_, manifest) in versions.items():
            for sample, record in manifest["files"].items():
                for profile in exp.models:
                    missing = set(profile["requires"]).difference(record["fields"])
                    if missing:
                        raise ValueError(
                            f"{version}/{sample}: {profile['id']} requires missing fields {sorted(missing)}"
                        )
        models = []
        for profile in exp.models:
            model = Recognizer(exp, profile)
            models.append(model)
            if trace:
                trace.event("模型就绪", f"{profile['id']} · {model.device}", model.source)

        implementation = {}
        for package, names in (
            ("utils.experiment", ("config.py",)),
            ("utils.readers", ("registry.py", "volleyball.py", "clip.py", "anatomy.py")),
            ("utils.experiment.inputs", ("build.py", "missing.py", "offset.py", "pairing.py", "replay.py")),
            ("utils.experiment.predict", ("runner.py", "skeletons.py", "predict.py")),
            ("atsr", ("observations.py", "pipeline.py", "recognition.py", "terminal.py")),
            ("atsr.recognizers", ("profiles.py", "mpgcn.py", "composer.py", "registry.py")),
        ):
            for name in names:
                implementation[package + "/" + name] = digest(package_files(package).joinpath(name))
        if any(model.spec["adapter"] == "mpgcn_volleyball" for model in models):
            package = "mpgcn.dataset.atsr_feeders"
            implementation[f"{package}/volleyball.py"] = digest(package_files(package).joinpath("volleyball.py"))
        for package in ("atsr.pad", "atsr.sor", "atsr.ofmr", "atsr.msfe"):
            for code in package_files(package).iterdir():
                if code.name.endswith(".py"):
                    implementation[f"{package}/{code.name}"] = digest(code)
        receipt = dict(
            input_versions={
                name: dict(
                    directory=folder.name,
                    identity=m["identity"],
                    generator=m["request"]["generator"],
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
                    profile=m.spec,
                    actual_weight_sha256=digest(m.source),
                    device=m.device,
                    person_ids=list(m.adapter.person_ids),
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
                    experiment=exp.spec,
                    dataset=exp.dataset,
                    repair=exp.repair,
                    recognizers=list(exp.models),
                ),
                sort_keys=False,
            )
        )
        rows = []
        files = {}
        for number, sample_id in enumerate(exp.spec["samples"], 1):
            for version, (folder, manifest) in versions.items():
                clip = load_clip(folder, manifest, sample_id)
                if trace:
                    trace.window(f"{number}/{len(exp.spec['samples'])}  片段 {sample_id} · {version}",
                                 clip.frames, clip.persons, canonical_names(joint_names(exp.dataset)))
                    trace.event("共享输入", folder / (sample_id + ".npz"),
                                f"源帧 {clip.frames[0]}–{clip.frames[-1]}   版本 {manifest['identity'][:12]}")
                    trace.read(clip.xy, clip.observed, clip.occupied, clip.ball, "X_in")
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
                        anchor=clip.anchor,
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
                        if trace:
                            trace.event("模型取帧", f"{name} · {method} · 坐标 {xy_key}",
                                        f"源帧 {clip.frames[times].tolist()}")
                        scores, features = model.predict(
                            clip,
                            arrays[xy_key],
                            arrays["remaining"] if method == "repaired_rmfm" else None,
                            times,
                            people,
                        )
                        if trace:
                            trace.prediction(name, exp.dataset["classes"], scores)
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
        save(out / "predictions.json", dict(classes=exp.dataset.get("classes", []), rows=rows))
        save(out / "run.json", receipt)
        (out / "run.log").write_text(
            f"{receipt['started']} start\n{now()} sealed {len(rows)} predictions\n"
        )
        for name in ("predictions.json", "run.json", "effective.yaml", "run.log"):
            files[name] = digest(out / name)
        save(out / "predictions_frozen.json", dict(files=files, rows=len(rows), finished=now()))
        if trace:
            trace.event("预测已封存", f"{len(rows)} 行", out / "predictions_frozen.json")
    except Exception as exc:
        save(out / "failure.json", dict(exception=type(exc).__name__, detail=str(exc)))
        raise
    return out / "predictions_frozen.json"
