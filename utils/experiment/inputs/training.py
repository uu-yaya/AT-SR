"""从登记的表 21 训练人体分路生成可复核、未冻结的选档证据。"""

from collections import defaultdict
from inspect import getfile
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from utils.io import read, sha
from utils.readers import anatomy
from utils.readers.registry import training_validator
from . import feasibility, population, table21, weight_evidence
from .build import fingerprint


def human_records(source, receipt_path, dataset, split):
    receipt = read(receipt_path)
    path = Path(receipt["artifact"])
    if sha(path) != receipt["sha256"]:
        raise ValueError("Damaged table 21 artifact")
    body = read(path)
    if (
        path.stem != fingerprint(body)
        or path.parent.name != "table21"
        or body["mode"] != "Verify"
        or body["synthetic"] != source.synthetic
        or body["dataset_sha256"] != sha(dataset)
        or body["source_sha256"] != source.registry_sha
        or body["audit_code"] != source.code
        or body["statistics_code"]
        != {
            p.name: sha(p)
            for p in (
                Path(m)
                for m in (table21.__file__, population.__file__, anatomy.__file__)
            )
        }
    ):
        raise ValueError("Table 21 version or dataset mismatch")
    partition = body["table21"][split]
    if (
        not body["status"][split]["human"]
        or partition["checks"]["human"]["state"] != "passed"
    ):
        raise ValueError(f"{split} skeletons have not passed verification")
    rows = [r for r in body["records"] if r["split"] == split]
    samples = {r["sample"] for r in rows}
    if (
        not samples
        or len(rows) != len(samples)
        or samples != set(source.registry["roster"][split])
        or partition["human"]["S"] != len(rows)
    ):
        raise ValueError(f"{split} membership or count differs")
    return path.parents[2], rows, partition["human"]["estimate"]


def collect(source, directory, rows, validate):
    by_video = defaultdict(list)
    records, candidates = [], []
    for r in rows:
        validate(r)
        sample, pose = r["sample"], r["sources"]["human"]
        if (
            not (source.root / pose["path"]).resolve().is_relative_to(source.root)
            or source.registry["hashes"].get(pose["path"]) != pose["sha256"]
        ):
            raise ValueError(f"{sample}: unregistered source")
        video, xy, valid, names = source.human_record(r)
        p = r["population"]
        path = directory / p["detail"]
        if (
            video != r["video"]
            or not path.resolve().is_relative_to(directory)
            or sha(path) != p["sha256"]
            or path.stem != p["sha256"]
        ):
            raise ValueError(f"{sample}: mismatched video or damaged table 21 detail")
        expected = population.detail_arrays(xy, valid, names)
        table21.validate_members(r, expected, valid)
        with np.load(path, allow_pickle=False) as detail:
            for key in ("observed", "scale", "H", "T", "estimate", "D", "E"):
                actual = detail[key]
                if actual.dtype != expected[key].dtype or not np.array_equal(
                    actual, expected[key]
                ):
                    raise ValueError(f"{sample}: inconsistent {key}")
        selected = expected["estimate"]
        if r["split"] == "train":
            plan = population.offset_plan(expected["H"], expected["E"])
            if any(p[k] != v for k, v in plan.items()):
                raise ValueError(f"{sample}: offset plan differs")
            candidates.append((sample, video, expected["E"]))
        if r["split"] == "train" and int(selected.sum()) != p["training_centers"]:
            raise ValueError(f"{sample}: inconsistent estimate denominator")
        t, m, j = np.nonzero(selected)
        by_video[video].append((j, expected["D"][t, m, j]))
        records.append(
            dict(
                sample=sample,
                video=video,
                count=len(t),
                detail=p["detail"],
                sha256=p["sha256"],
                pose_sha256=pose["sha256"],
            )
        )
    data = {}
    for video, clips in by_video.items():
        joints = np.concatenate([j for j, _ in clips])
        deviations = np.concatenate([d for _, d in clips])
        data[video] = [deviations[joints == j] for j in range(len(names))]
    return data, records, names, candidates


def store_tail(folder, artifacts, tail):
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder) as tmp:
        np.savez_compressed(tmp, **tail)
        tmp.flush()
        digest = sha(tmp.name)
        dest = folder / (digest + ".npz")
        try:
            dest.hardlink_to(tmp.name)
        except FileExistsError:
            if sha(dest) != digest:
                raise ValueError(f"Damaged tail reference {dest}")
    return dict(
        detail=str(dest.relative_to(artifacts)),
        sha256=digest,
        comparison="D > x",
        log_axis="omit_zero_keep_raw_counts",
    )


def generator(validate):
    return {
        p.name: sha(p)
        for p in (
            Path(__file__),
            Path(weight_evidence.__file__),
            Path(feasibility.__file__),
            Path(getfile(feasibility.segment_bounds)),
            Path(getfile(validate)),
            Path(population.__file__),
            Path(anatomy.__file__),
            Path(table21.__file__),
        )
    }


def prepare_evidence(source, receipt_path, dataset, shared, artifacts):
    directory, rows, expected = human_records(source, receipt_path, dataset, "train")
    validate = training_validator(source.exp.cfg["adapter"])
    data, records, names, candidates = collect(source, directory, rows, validate)
    result, tail = weight_evidence.analyze(data)
    if any(r["n"] != expected for r in result["levels"]):
        raise ValueError("Training center count differs from table 21")
    result.update(
        ok=True,
        feasibility=feasibility.summarize(candidates, result["levels"]),
        choices=[
            feasibility.choice(row, names)
            for row in result["levels"]
            if row["weights"] is not None
        ],
        protocol=dict(
            basis_points=list(weight_evidence.BASIS_POINTS),
            rank="(n-1)p",
            interpolation="linear",
            comparison="D > threshold",
            population="train",
        ),
        training_id=fingerprint(records),
        synthetic=source.synthetic,
        training=dict(
            videos=sorted(data),
            joints=names,
            clips=len(rows),
            centers=expected,
            records=records,
            registry=source.registry_sha,
        ),
        generator=generator(validate),
        figure14=dict(
            **store_tail(shared / "tails", artifacts, tail), denominator=expected
        ),
    )
    return result
