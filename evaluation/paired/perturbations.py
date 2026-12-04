import numpy as np

from atsr.recognizers.profiles import verify
from experiments.f1.config import protocol
from experiments.f1.sampling import draw_shared, reconstruct


def version_inputs(exp, clip):
    """One coordinate array per version. Related generated conditions reuse the same draw."""
    draws = {}
    for spec in exp.spec["perturbations"]:
        mode = spec["source"]
        if mode == "clean":
            xy = clip.xy
        elif mode == "frozen":
            if "samples" in spec:
                record = spec["samples"][clip.name]
                path = exp.root / record["path"]
                verify(path, record["sha256"])
                archived = np.load(path, allow_pickle=False)
            else:
                archived = exp.frozen.row(spec["id"], clip.name)
            xy = archived[:,clip.persons]
        else:
            _, matrix, frozen = protocol()
            row = matrix[spec["id"]]
            if row["condition"] == "P0":
                raise ValueError("Use source: clean for P0")
            draw = int(row["draw"])
            if draw not in draws:
                conditions = {}
                for entry in matrix.values():
                    missing = entry["missing"]
                    conditions[entry["condition"]] = dict(missing="原始" if missing=="none" else missing,
                        missing_pct={"none":0,"S10":10,"P20":20}[missing],length=5,
                        magnitude=int(entry["offset_L"]),ratio=int(entry["offset_pct"]),mode="加权")
                cfg = dict(frozen, master_seed=frozen["development_master"])
                # Sample in official track order and return arrays in the dataset's order.
                native = clip.xy[:,np.argsort(clip.persons)]
                gaps, units = draw_shared(native,clip.name,draw,exp.spec["split"],conditions,cfg,
                    np.asarray(frozen["joint_weights"]),tuple(np.asarray(part) for part in frozen["joint_parts"]),["weighted"])
                draws[draw] = native,conditions,gaps,units
            native,conditions,gaps,units = draws[draw]
            xy = reconstruct(native,conditions[row["condition"]],gaps,units)[:,clip.persons]
        if xy.shape != (len(clip.frames), len(clip.persons), 17, 2) or not np.isfinite(xy).all():
            raise ValueError(f"Invalid pose observations for {clip.name}, {spec['id']}")
        yield spec["id"],xy
