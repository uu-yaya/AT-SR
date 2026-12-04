"""Label-blind prediction. Repair once per shared version, then select each model's native frames."""
from pathlib import Path
from importlib.resources import files as package_files
import platform

import numpy as np
import torch

from atsr.access import install_blind_guard
from atsr.recognizers.profiles import artifact, digest, resource
from atsr.recognizers.registry import RECOGNIZERS
from evaluation.io import bits, now, save
from .config import Experiment
from .data import indices, DATASETS
from .perturbations import version_inputs


class Recognizer:
    def __init__(self, exp, spec):
        self.spec = spec
        self.source = artifact(exp.root,spec,"weight")
        self.adapter = RECOGNIZERS[spec["adapter"]](exp.root,spec)
        self.device = self.adapter.device
        self.class_indices = indices(spec["classes"],exp.dataset["classes"])

    def select(self, clip):
        times = clip.select(self.spec)
        self.adapter.check_frames(clip.frames,clip.frames[times])
        return times, indices(clip.persons,self.adapter.person_ids)

    def predict(self, clip, xy, remaining, times, people):
        crop = xy[times][:,people]
        ball = clip.ball[times]
        mask = remaining[times][:,people] if remaining is not None else None
        inputs_needed = self.spec["requires"]
        scores,inputs = self.adapter.predict(crop,ball,remaining=mask,
            joint_types=clip.joint_types[times][:,people] if "joint_types" in inputs_needed else None,
            boxes=clip.boxes[times][:,people] if "boxes" in inputs_needed else None)
        return scores[self.class_indices],dict(zip(self.spec["features"],inputs,strict=True))


def run(config, directory, only=None):
    install_blind_guard()
    exp = Experiment.read(config,only)
    out = Path(directory).resolve()
    out.mkdir(parents=True,exist_ok=False)
    try:
        dataset = DATASETS[exp.dataset["adapter"]](exp)
        models = [Recognizer(exp,spec) for spec in exp.models]
        implementation = {}
        for package,names in (("evaluation.paired",("config.py","data.py","frozen.py","pose_metadata.py","perturbations.py","runner.py")),
                              ("atsr",("pipeline.py","recognition.py")),
                              ("atsr.recognizers",("profiles.py","mpgcn.py","composer.py","registry.py"))):
            for name in names:
                implementation[package+"/"+name] = digest(package_files(package).joinpath(name))
        receipt = dict(config_sha256=exp.fingerprints, experiment=exp.spec, dataset=exp.dataset,
                       repair=exp.repair, pad_parameters_sha256=digest(resource("parameters.json")),
                       implementation_sha256=implementation,
                       recognizers=[dict(profile=m.spec,actual_weight_sha256=digest(m.source),device=m.device) for m in models],
                       env=dict(python=platform.python_version(), numpy=np.__version__,torch=str(torch.__version__)),
                       samples={},shared=[],started=now())
        rows = []
        files = {}
        for sample_id in exp.spec["samples"]:
            clip = dataset.read(sample_id)
            receipt["samples"][sample_id] = clip.sources
            for version,xy in version_inputs(exp,clip):
                observed = np.isfinite(xy).all(axis=-1) & np.any(xy!=0,axis=-1)
                occupied = observed.any(axis=(0,2))
                result = exp.repair_window(xy,observed=observed,occupied=occupied)
                case = out / sample_id / version
                case.mkdir(parents=True)
                coord_path = case / "coordinates.npz"
                np.savez_compressed(coord_path,input=xy,repaired=result.coordinates,remaining=result.M_remain,
                    observed=result.pad.observed,occupied=result.pad.occupied,frames=clip.frames,persons=clip.persons)
                files[str(coord_path.relative_to(out))] = digest(coord_path)
                hashes = {"input": bits(xy),"repaired":bits(result.coordinates)}
                receipt["shared"].append(dict(sample=sample_id,version=version,coordinate_sha256=hashes,
                    frames=clip.frames.tolist(),persons=clip.persons.tolist(),repairs=1,
                    observed=int(result.pad.observed.sum()),remaining=int(result.M_remain.sum())))
                for model in models:
                    name = model.spec["id"]
                    times,people = model.select(clip)
                    methods = exp.methods_for(model.spec)
                    for method in methods:
                        before = method == "input"
                        xy_key = "input" if before else "repaired"
                        scores,features = model.predict(clip,xy if before else result.coordinates,
                            result.M_remain if method=="repaired_rmfm" else None, times,people)
                        if exp.spec.get("keep_features",False):
                            fp = case / f"{name}_{method}.npz"
                            np.savez_compressed(fp,**features)
                            files[str(fp.relative_to(out))] = digest(fp)
                        rows.append(dict(sample=sample_id,version=version,model=name,method=method,
                            frames=clip.frames[times].tolist(),persons=clip.persons[people].tolist(),
                            coordinate_sha256=hashes[xy_key],ball_sha256=bits(clip.ball[times]),
                            boxes_sha256=bits(clip.boxes[times][:,people]) if "boxes" in model.spec["requires"] else None,
                            features_sha256={k:bits(v) for k,v in features.items()},
                            logits=scores.tolist(),prediction=int(scores.argmax())))
        save(out/"predictions.json",dict(classes=exp.dataset["classes"],rows=rows))
        save(out/"run.json",receipt)
        for name in ("predictions.json","run.json"):
            files[name] = digest(out/name)
        save(out/"predictions_frozen.json",dict(files=files,rows=len(rows),finished=now()))
    except Exception as exc:
        save(out/"failure.json",dict(exception=type(exc).__name__,detail=str(exc)))
        raise
    return out/"predictions_frozen.json"
