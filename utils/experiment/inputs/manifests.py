"""P0 缺失清单。记录 (原槽位, 关节, 窗口帧)，导出时按 (帧, 槽位, 关节) 写入。"""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np

from utils.io import bits, read, save, sha
from . import PreparedPerturbation
from .build import fingerprint, store_clip
from .streams import research_stream
from .missing import PARTS

PART_NAMES = ("head", "left_arm", "right_arm", "left_leg", "right_leg")
PART_JOINTS = (PARTS[-1], *PARTS[:-1])
OFFSETS = {f"C{i}" for i in range(3, 14)}
SCREENING = ("Rand", "Part-5f")
MASKS = {"C1": "Rand", "C2": "Part-5f", "C5": "Rand", "C6": "Part-5f", "C7": "Rand", "C15": "Part-10f"}


def protocol(path: Path, *, clean_only: bool):
    data = read(path)
    if not isinstance(data["version"], str) or not data["version"].strip():
        raise ValueError("Missing protocol version")
    if clean_only and set(data) == {"version"}:
        return data
    seeds = data["seeds"]
    if (
        set(data) != {"version", "seeds", "numpy", "generator", "derivation"}
        or not isinstance(seeds, list)
        or data["generator"] != "PCG64"
        or data["numpy"] != np.__version__
        or data["derivation"] != "sha256-le32-v1"
        or len(seeds) != 3
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or len(set(seeds)) != 3
    ):
        raise ValueError("Expected registered generator and three independent round seeds")
    return {"version": data["version"]} if clean_only else data


def manifest(raw, key, seed):
    mask = np.zeros_like(raw.observed)
    slots = np.flatnonzero(raw.occupied).tolist()
    purpose = key["purpose"]
    regions = []
    if slots and purpose == "Rand":
        rng = research_stream(seed, key)
        eligible = raw.observed.transpose(1, 2, 0)
        mask.transpose(1, 2, 0)[eligible] = rng.random(int(eligible.sum())) < 0.1
    elif slots:
        duration = {"Part-5f": 5, "Part-10f": 10}[purpose]
        population = [(m, p) for p in range(5) for m in slots]
        indices = research_stream(seed, key).choice(len(population), len(slots), replace=False)
        for index in indices:
            m, p = population[index]
            start = int(research_stream(seed, key, position=[m, p]).integers(21 - duration))
            zone = (slice(start, start + duration), m, PART_JOINTS[p])
            mask[zone] = raw.observed[zone]
            regions.append(
                dict(slot=m, part=PART_NAMES[p], start=start, length=duration, added=int(mask[zone].sum()))
            )
    item = dict(
        **key,
        seed=seed,
        slots=slots,
        observations=int(raw.observed.sum()),
        regions=regions,
        skipped=not slots,
        retries=0,
        added=np.argwhere(mask.transpose(1, 2, 0)).tolist(),
    )
    item["miss_id"] = fingerprint(item)
    return item, mask


def content(array):
    return dict(dtype=array.dtype.str, shape=list(array.shape), sha256=bits(array))


def publish(root, mode, clip, mask, *, record=None):
    if record is None:
        xy = clip.xy.copy()
        xy[mask] = 0
        record = PreparedPerturbation(xy=xy, missing=mask, offset=np.zeros_like(mask))
    elif not np.array_equal(record.missing, mask):
        raise ValueError("Missing mask differs from the proposed observation")
    xy = record.xy
    obs = clip.observed & ~mask
    value = dict(
        xy=content(xy),
        observed=content(obs),
        occupied=content(clip.occupied),
        persons=content(clip.persons),
        frames=content(clip.frames),
        anchor=clip.anchor,
        ball=content(clip.ball),
    )
    if clip.joint_types is not None:
        value["joint_types"] = content(clip.joint_types)
    truth = dict(
        reference=content(clip.xy),
        reference_observed=content(clip.observed),
        missing=content(mask),
        offset=content(record.offset),
    )
    if record.direction is not None:
        truth["direction"] = content(record.direction)
    public_id, truth_id = fingerprint(value), fingerprint(truth)
    dest = root / mode / ("paired" if record.direction is not None else "missing") / "clips"
    dest.mkdir(parents=True, exist_ok=True)
    folder = dest / fingerprint([clip.name, public_id, truth_id])
    with TemporaryDirectory(dir=dest) as temporary:
        stage = Path(temporary) / "stage"
        (stage / "evaluation_only").mkdir(parents=True)
        files = store_clip(stage, clip, clip.observed, record)
        with FileLock(str(folder) + ".lock"):
            if not folder.exists():
                stage.rename(folder)
            path = folder / (clip.name + ".npz")
            evaluation = folder / "evaluation_only" / path.name
            if sha(path) != files["observable"] or sha(evaluation) != files["truth"]:
                raise ValueError(f"Conflicting contents at {folder}")
    return dict(
        observable=str(path.relative_to(root)),
        evaluation_only=str(evaluation.relative_to(root)),
        observable_id=public_id,
        truth_id=truth_id,
        files=files,
    )


def read_binding(path: Path, field: str):
    """只对不存在的登记补算。空记录和无效摘要在复取或重算前均须拒绝。"""
    if not path.exists():
        return None
    entry = read(path)
    if (
        not isinstance(entry, dict)
        or set(entry) != {field, "sha256"}
        or not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in entry.values())
    ):
        raise ValueError(f"Invalid manifest binding: {path}")
    return entry


def registered_mask(root, clip, key, seed, operation, generation, sampler=manifest):
    """抽样与断点复取分开。已登记内容不能由待核验清单重新定标。"""
    index = root / "bindings"
    records = root / "manifests"
    index.mkdir(parents=True, exist_ok=True)
    records.mkdir(parents=True, exist_ok=True)
    pointer = index / (fingerprint(key) + ".json")
    with FileLock(str(pointer) + ".lock"):
        existing = read_binding(pointer, "miss_id")
        if existing is not None and operation == "resume":
            path = records / (existing["miss_id"] + ".json")
            if not path.resolve().is_relative_to(records) or sha(path) != existing["sha256"]:
                raise ValueError(f"Damaged manifest: {key}")
            item = read(path)
            expected = {**key, "seed": seed}
            if (
                any(item[k] != v for k, v in expected.items())
                or fingerprint({k: v for k, v in item.items() if k != "miss_id"}) != existing["miss_id"]
                or item["miss_id"] != existing["miss_id"]
            ):
                raise ValueError(f"Manifest mismatch: {key}")
            mask = np.zeros_like(clip.observed)
            for m, j, t in item["added"]:
                if not clip.observed[t, m, j] or mask[t, m, j]:
                    raise ValueError(f"Invalid missing point: {key}")
                mask[t, m, j] = True
            generation["reused"] += 1
        else:
            item, mask = sampler(clip, key, seed)
            generation["generated"] += 1
            path = records / (item["miss_id"] + ".json")
            if existing is not None and existing["miss_id"] != item["miss_id"]:
                raise ValueError(f"Regeneration differs: {key}")
            if path.exists() and read(path) != item:
                raise ValueError(f"Conflicting manifest: {path}")
            if not path.exists():
                save(path, item)
            if existing is None:
                save(pointer, dict(miss_id=item["miss_id"], sha256=sha(path)))
            elif sha(path) != existing["sha256"]:
                raise ValueError(f"Manifest digest mismatch: {path}")
    return item, mask


def mask_context(source,options,directory,artifacts,*,clean_only=False):
    operation = options.get("operation", "regenerate")
    if operation not in ("resume", "regenerate"):
        raise ValueError("Invalid missing manifest operation")
    generation = {"generated": 0, "reused": 0}
    store = artifacts / options["mode"] / "missing"
    config = protocol(directory / options["protocol"], clean_only=clean_only)
    implementation = {
        f: sha(Path(__file__).with_name(f)) for f in ["manifests.py", "streams.py", "missing.py", "build.py"]
    }
    if not clean_only:
        # 版本只登记 Verify/Debug 复现依据，不作正式冻结。
        version = store / "protocols" / (fingerprint([source.synthetic, config["version"]]) + ".json")
        version.parent.mkdir(parents=True, exist_ok=True)
        registration = {"protocol": config, "implementation": implementation}
        with FileLock(str(version) + ".lock"):
            if version.exists():
                previous = read(version)
                if previous.get("implementation") != implementation:
                    raise ValueError("Generator implementation differs from the registered version")
                if previous != registration:
                    raise ValueError("Protocol version already registered with different settings")
            else:
                save(version, registration)
    return operation, generation, store, config, implementation


def original_id(source,split,video,clip):
    return fingerprint(
        dict(
            data=source.version,
            split=split,
            video=video,
            anchor=clip.anchor,
            ball=content(clip.ball),
            xy=content(clip.xy),
            frames=content(clip.frames),
            observed=content(clip.observed),
            occupied=content(clip.occupied),
            persons=content(clip.persons),
        )
    )


def prepare_missing(source, options, directory, artifacts):
    conditions = options["conditions"]
    if (
        not isinstance(conditions, list)
        or not conditions
        or len(set(conditions)) != len(conditions)
        or set(conditions) - OFFSETS - MASKS.keys() - {"C0"}
    ):
        raise ValueError("Expected unique supported conditions")
    requested = sorted(conditions, key=lambda c: int(c[1:]))
    clean_only = requested == ["C0"]
    operation,generation,store,config,implementation=mask_context(
        source,options,directory,artifacts,clean_only=clean_only)
    inputs, manifests, originals = [], [], []
    coverage: dict[str, dict] = {}
    for split, video, clip in source.clips():
        if clip.observed.shape[::2] != (20, 17):
            raise ValueError("Expected COCO17, 20 frames")
        source_id = original_id(source,split,video,clip)
        count = coverage.setdefault(split, dict(originals=0, observations=0, versions=0, input_records=0))
        count["originals"] += 1
        count["observations"] += int(clip.observed.sum())
        originals.append(
            dict(
                split=split,
                video=video,
                anchor=clip.anchor,
                source_id=source_id,
                frames=clip.frames.tolist(),
                persons=clip.persons.tolist(),
                label_key=clip.name,
                slots=clip.observed.sum(axis=(0, 2)).tolist(),
                sources=clip.sources,
            )
        )
        available: dict[tuple, tuple] = {}
        for condition in requested:
            rounds: tuple[int | None, ...] = (None,) if condition == "C0" else (1, 2, 3)
            for draw in rounds:
                count["input_records"] += 1
                seed = None if draw is None else config["seeds"][draw - 1]
                base = dict(
                    protocol=config["version"],
                    data=source.version,
                    split=split,
                    video=video,
                    anchor=clip.anchor,
                    draw=draw,
                    source_id=source_id,
                    synthetic=source.synthetic,
                )
                applied = MASKS.get(condition)
                needs = SCREENING if condition in OFFSETS else ([applied] if applied else [])
                for purpose in needs:
                    if (draw, purpose) not in available:
                        item, mask = registered_mask(
                            store, clip, dict(**base, purpose=purpose), seed, operation, generation
                        )
                        available[draw, purpose] = (item["miss_id"], mask)
                        manifests.append(item)
                miss_id, mask = available[draw, applied] if applied else (None, np.zeros_like(clip.observed))
                screening = [available[draw, p][0] for p in SCREENING] if condition in OFFSETS else []
                binding = dict(**base, condition=condition, seed=seed, miss_id=miss_id, screening=screening)
                if condition in OFFSETS:
                    output = dict(state="awaiting_offset")
                else:
                    output = dict(
                        state="verification_only", **publish(artifacts, options["mode"], clip, mask)
                    )
                inputs.append(dict(**binding, input_id=fingerprint(binding), **output))
    for count in coverage.values():
        count["versions"] = sum(1 if c == "C0" else 3 for c in requested)
        if count["input_records"] != count["versions"] * count["originals"]:
            raise ValueError("Incomplete mask coverage")
    originals.sort(key=lambda r: (r["split"], r["video"], r["anchor"]))
    inputs.sort(key=lambda r: (r["split"], r["video"], r["anchor"], int(r["condition"][1:]), r["draw"]))
    manifests.sort(key=lambda m: (m["split"], m["video"], m["anchor"], m["draw"], m["purpose"]))
    return dict(
        ok=True,
        random_streams=None
        if clean_only
        else dict(
            derivation=config["derivation"],
            purpose_attempt=1,
            fields=["protocol", "data", "split", "video", "anchor", "draw", "purpose", "attempt", "position"],
            encoding="json.dumps(sort_keys=True,allow_nan=False), UTF-8, SHA256 <u4, SeedSequence([seed,*words])",
            position="null or [slot, part_index] for start",
            parts=list(PART_NAMES),
            added_axes=["slot", "joint", "frame"],
            axes=["frame", "slot", "joint", "xy"],
        ),
        synthetic=source.synthetic,
        protocol=config,
        originals=originals,
        coverage=coverage,
        inputs=inputs,
        manifests=manifests,
        totals=totals(manifests),
        generator=implementation,
    ), generation


def totals(manifests):
    """每份清单仅计算一次，跨片段合并分子、分母后计算比例。"""
    groups: dict[tuple, dict] = {}
    for item in manifests:
        key = item["split"], item["purpose"], item["draw"]
        row = groups.setdefault(
            key,
            dict(
                split=key[0],
                purpose=key[1],
                draw=key[2],
                clips=0,
                observations=0,
                eligible=0,
                selected=0,
                positive=0,
                zero=0,
                person_frames=0,
                added=0,
                retries=0,
                skipped=0,
            ),
        )
        row["clips"] += 1
        row["observations"] += item["observations"]
        row["retries"] += item["retries"]
        row["skipped"] += int(item["skipped"])
        if item["purpose"] != "Rand":
            row["eligible"] += 5 * len(item["slots"])
        row["selected"] += len(item["regions"])
        row["positive"] += sum(c["added"] > 0 for c in item["regions"])
        row["zero"] += sum(c["added"] == 0 for c in item["regions"])
        row["person_frames"] += len({(m, t) for m, _, t in item["added"]})
        row["added"] += len(item["added"])
    for row in groups.values():
        row["rate"] = row["added"] / row["observations"] if row["observations"] else None
        row["selected_rate"] = row["selected"] / row["eligible"] if row["eligible"] else None
    return [groups[k] for k in sorted(groups)]
