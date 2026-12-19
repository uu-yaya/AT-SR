"""独立封存生成依据与稀疏清单。受检清单不能更新已有核验基准。"""

from pathlib import Path
from filelock import FileLock
import numpy as np

from utils.io import read, save, sha
from utils.readers.anatomy import joint_names
from .build import fingerprint
from .manifests import content, original_id
from .population import population, offset_plan

KINDS = {
    "miss_id": "missing/manifests",
    "off_id": "offsets/manifests",
    "direction_id": "directions/records",
}


def compare(name, actual, expected):
    """比较 JSON 的类型与有序成员，先给首处差异，再依赖完整内容摘要。"""
    if type(actual) is type(expected):
        if isinstance(expected, dict):
            for k in expected:
                if k not in actual:
                    raise ValueError(f"{name}.{k}: expected present, got absent")
                compare(f"{name}.{k}", actual[k], expected[k])
            if extra := actual.keys() - expected.keys():
                raise ValueError(
                    f"{name}: expected registered fields, got extra {sorted(extra)}"
                )
            return
        if isinstance(expected, list):
            for i, (a, b) in enumerate(zip(actual, expected)):
                compare(f"{name}[{i}]", a, b)
            if len(actual) != len(expected):
                raise ValueError(
                    f"{name}[{min(len(actual), len(expected))}]: expected length {len(expected)}, got {len(actual)}"
                )
            return
        if actual == expected and (
            not isinstance(expected, float) or actual.hex() == expected.hex()
        ):
            return
    raise ValueError(f"{name}: expected {str(expected)[:120]}, got {str(actual)[:120]}")


def original(split, video, clip, source, names):
    p = population(clip.xy, clip.observed, names)
    origin = original_id(source, split, video, clip)
    fields = {
        k: content(getattr(clip, k))
        for k in (
            "xy",
            "observed",
            "occupied",
            "persons",
            "frames",
            "ball",
            "joint_types",
        )
        if getattr(clip, k) is not None
    }
    row = dict(
        split=split,
        video=video,
        anchor=clip.anchor,
        sample=clip.name,
        sources=clip.sources,
        frames=clip.frames.tolist(),
        persons=clip.persons.tolist(),
        occupied=clip.occupied.tolist(),
        slots=clip.observed.sum((0, 2)).tolist(),
        scales=p["scale"].tolist(),
        bins=p["bins"].tolist(),
        measured=p["measured"].sum(0).tolist(),
        fields=fields,
        ball_frames=int(np.any(clip.ball != 0, axis=-1).sum()),
        members={
            k: np.packbits(p[k], bitorder="little").tobytes().hex()
            for k in ("H", "T", "E")
        },
        **offset_plan(p["H"], p["E"]),
    )
    return origin, row, p


def sparse_path(root, kind, key, mode):
    folder = root / mode / KINDS[kind]
    path = folder / (key + ".json")
    if not path.resolve().is_relative_to(folder):
        raise ValueError(f"Unregistered path {path}")
    return path


def records(root, inputs, prior=None, *, mode="Verify"):
    items: dict = {k: {} for k in KINDS}
    for row in inputs:
        for kind in KINDS:
            keys = list(row["screening"]) if kind == "miss_id" else []
            if row.get(kind):
                keys.append(row[kind])
            for key in keys:
                if key in items[kind]:
                    continue
                path = sparse_path(root, kind, key, mode)
                doc = read(path)
                if prior is not None:
                    compare(f"{kind} {key}", doc, prior[kind][key])
                if (
                    doc[kind] != key
                    or fingerprint({k: v for k, v in doc.items() if k != kind}) != key
                ):
                    raise ValueError(f"Unbound sparse record {path}")
                items[kind][key] = doc
    return items


def versions(result):
    return {
        k: result[k]
        for k in (
            "generator",
            "direction_generator",
            "protocol",
            "dataset_sha256",
            "source_reader_sha256",
            "reader",
            "implementation",
            "numpy",
            "precision",
            "multipliers",
            "feature_dependencies",
        )
        if k in result
    }


def verifier_version():
    return {
        name: sha(Path(__file__).with_name(name))
        for name in (
            "acceptance.py",
            "b2.py",
            "reconstruction.py",
            "population.py",
            "verify_replay.py",
            "dependencies.py",
            "recovery.py",
        )
    }


def handoff_identity(row, sample):
    identity = {
        k: v
        for k, v in row.items()
        if k not in ("observable", "evaluation_only", "files", "trace")
    }
    if "label_key" in identity:
        compare("label_key", identity["label_key"], sample)
    else:
        identity["label_key"] = sample
    return identity


def local_reference(folder, ref):
    path = folder / Path(ref["path"]).name
    if (
        path.resolve() != path
        or len(ref["binding"]) != 64
        or any(c not in "0123456789abcdef" for c in ref["binding"])
    ):
        raise ValueError("Invalid acceptance path")
    return dict(ref, path=str(path))


def read_seal(ref, *, scope="synthetic-Verify"):
    path = Path(ref["path"])
    sealed = read(path)
    if (
        sha(path) != ref["sha256"]
        or path.stem != fingerprint(sealed)
        or path.parent.name != "accepted"
        or sealed["scope"] != scope
    ):
        raise ValueError("Missing or damaged independent acceptance record")
    return sealed


def by_identity(inputs):
    return sorted(
        inputs,
        key=lambda r: (r["split"], r["video"], r["anchor"], r["condition"], r["draw"]),
    )


def registry(folder):
    """独立于工作文件和单个基准的 Verify 使用方索引，不能用于生成新基准。"""
    file = folder / "consumers.json"
    if file.resolve() != file:
        raise ValueError("Invalid Verify consumer index path")
    if not file.exists():
        if any(folder.glob("*.ref")) or any(folder.glob("*.json")):
            raise ValueError("Missing Verify consumer index")
        return {"items": {}, "replaced": {}}
    index = read(file)
    compare("consumer index", fingerprint(index["registry"]), index["digest"])
    return index["registry"]


def consumers(folder, *, active=False):
    data = registry(folder)
    return {
        k: item
        for k, item in data["items"].items()
        if not active or k not in data["replaced"]
    }


def publish_index(folder, data, identity, replace):
    if replace is not None:
        if (
            identity == replace
            or replace not in data["items"]
            or identity in data["replaced"]
        ):
            raise ValueError("Invalid weight succession")
        compare(
            "previous weight upgrade",
            data["replaced"].setdefault(replace, identity),
            identity,
        )
    save(folder / "consumers.json", dict(registry=data, digest=fingerprint(data)))


def usage(entry, inputs):
    fields = (
        "source_id",
        "split",
        "video",
        "anchor",
        "draw",
        "condition",
        "input_id",
        "screening",
        "miss_id",
        "off_id",
        "direction_id",
        "observable",
        "evaluation_only",
    )
    return dict(
        sha256=entry["sha256"],
        rows=[{k: r[k] for k in fields if k in r} for r in inputs],
    )


SUMMARY_FIELDS = {
    "inputs": "input_id",
    "manifests": "miss_id",
    "selections": "off_id",
    "directions": "direction_id",
}


def summary_layout(result):
    return dict(
        order={
            k: [item[identity] for item in result[k]]
            for k, identity in SUMMARY_FIELDS.items()
            if k in result
        },
        metadata={
            k: v
            for k, v in result.items()
            if k not in SUMMARY_FIELDS and k not in ("totals", "pairs")
        },
    )


def register(root, stage, source, cfg, result, previous, *, upgrade=None):
    from .reconstruction import verify_batch

    inputs = result["inputs"]
    samples = {}
    for split, v, clip in source.clips():
        origin, info, _ = original(split, v, clip, source, joint_names(cfg))
        if origin in samples:
            raise ValueError("Duplicate accepted source")
        samples[origin] = info
    sparse = records(root, inputs)
    for field, kind in [("selections", "off_id"), ("directions", "direction_id")]:
        for item in result.get(field, []):
            compare(field, sparse[kind][item[kind]], item)
    for item in result.get("manifests", []):
        if "added" in item:
            compare("missing", sparse["miss_id"][item["miss_id"]], item)
    rows = by_identity(inputs)
    index = [(i["source_id"], i["condition"], i["draw"]) for i in rows]
    if len(set(index)) != len(rows) or set(samples) != {r[0] for r in index}:
        raise ValueError("Duplicate or incomplete acceptance coverage")
    sealed = dict(
        scope="synthetic-Verify" if source.synthetic else "registered-Verify",
        stage=stage,
        versions=versions(result),
        # 只登记还原汇总需要的原始顺序和元数据，逐点内容引用已封存明细。
        layout=summary_layout(result),
        sources=samples,
        registration=getattr(source, "registration", None),
        classes=cfg["classes"],
        inputs=rows,
        sparse=sparse,
        axes=dict(
            xy=["frame", "slot", "joint", "xy"],
            observations=["frame", "slot", "joint"],
            members="packbits-little frame slot joint",
            selection=["slot", "joint", "frame"],
        ),
        implementation=verifier_version(),
    )
    if previous is not None:
        compare("regeneration", sealed, read_seal(previous, scope=sealed["scope"]))
    target = root / "Verify" / "accepted"
    target.mkdir(parents=True, exist_ok=True)
    # 引用不依赖实际抽中点或受扰内容。缺失的历史记录不得从待验产物补写。
    identity = fingerprint(
        [
            stage,
            sorted(samples),
            index,
            versions(result),
            sorted(
                {
                    s["weight_sha256"]
                    for s in result.get("selections", [])
                    if "weight_sha256" in s
                }
            ),
        ]
    )
    link = target / (identity + ".ref")
    path = target / (fingerprint(sealed) + ".json")
    with FileLock(str(link) + ".lock"):
        data = registry(target)
        index_data = data["items"]
        original_ref = None
        baseline = sealed
        if link.exists():
            original_ref = local_reference(target, read(link))
            prior = read_seal(original_ref, scope=sealed["scope"])
            compare("registered", sealed, prior)
            compare("consumers", index_data.get(identity), usage(original_ref, rows))
            if original_ref["path"] != str(path):
                raise ValueError("Acceptance record path differs")
            baseline = prior
        elif previous is not None or path.exists() or identity in index_data:
            raise ValueError("Missing acceptance binding")

        # 新旧引用走同一验收顺序。回放完成后，以核验过的加权清单重验配对，最后才发布。
        verify_batch(source, cfg, root, baseline, mode=result["mode"])
        pairs = []
        replace = None
        if upgrade is not None:
            from .dependencies import compare_pairs

            controls = upgrade["uniform"]
            pairs = compare_pairs(
                [*baseline["inputs"], *controls.values()],
                {**upgrade["selections"], **baseline["sparse"]["off_id"]},
            )
            expected = {
                r["input_id"]
                for r in baseline["inputs"]
                if r["condition"] == "C4" and (r["source_id"], r["draw"]) in controls
            }
            if {r["C4"] for r in pairs if r["state"] == "passed"} != expected:
                raise ValueError("Incomplete C4/C13 checks after independent replay")
            replace = upgrade["replace"]

        if original_ref is not None:
            if replace is not None:
                publish_index(target, data, identity, replace)
            return original_ref, pairs
        save(path, sealed)
        entry = dict(path=str(path), sha256=sha(path), binding=identity)
        index_data[identity] = usage(entry, rows)
        save(link, entry)
        try:
            publish_index(target, data, identity, replace)
        except BaseException:
            link.unlink()
            raise
        return entry, pairs
