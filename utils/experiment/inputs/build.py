"""一次构建各方法共用的观测输入。独立保存的评分真值仅在准备阶段写入。"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from filelock import FileLock

from atsr.terminal import add_options, current, terminal
from atsr.observations import observed_coordinates
from atsr.recognizers.profiles import digest, verify
from ..config import Experiment
from utils.io import observed, read, save
from . import PreparedPerturbation, pairing
from .streams import independent_seed, validate_source_roles
from .missing import check_inferred_occupancy, missing_mask
from .replay import replay_clip, replay_file
from .offset import add_offsets
from utils.readers.clip import Clip, frame_offsets
from utils.readers.registry import checked_samples, reader_type, reader_identity
from utils.readers.anatomy import COCO, joint_names, canonical_names, normalize


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def perturb(raw, operations, seed, *, names=COCO, valid=None):
    record = perturb_record(raw, operations, seed, names, valid, "independent")
    return record.xy, record.missing, record.offset


def perturb_record(raw, operations, seed, names, valid, context, *, clip=None):
    if set(operations) - {"missing", "offset"}:
        raise ValueError("Unknown perturbation")
    valid = observed(raw) if valid is None else valid
    reference = observed_coordinates(raw, valid)
    xy = reference.copy()
    mask_rng, pick_rng, angle_rng = np.random.SeedSequence(seed).spawn(3)
    missing = missing_mask(xy, valid, operations.get("missing"), mask_rng)
    if clip is not None:
        check_inferred_occupancy(valid, missing, clip.occupied, context)
    offset, direction, audit = add_offsets(
        xy, reference, valid, valid & ~missing, operations.get("offset"), names, pick_rng, angle_rng, context
    )
    xy[missing] = 0
    return PreparedPerturbation(xy=xy, missing=missing, offset=offset, direction=direction, audit=audit)


def generator_identity(archived):
    base = Path(__file__).resolve().parent
    names = ["__init__.py", "build.py", "missing.py", "replay.py" if archived else "pairing.py"]
    if not archived:
        names += ["offset.py", "streams.py", "../../readers/registry.py"]
    names += ["../../readers/anatomy.py", "../../readers/clip.py", "../../io.py"]
    implementations = {p: digest(base / p) for p in sorted(names)}
    import atsr.observations as observations
    implementations["atsr/observations.py"] = digest(Path(observations.__file__))
    import atsr.recognizers.profiles as profiles
    implementations["atsr/recognizers/profiles.py"] = digest(Path(profiles.__file__))
    return dict(kind="archive_import" if archived else "generated", version=2,
                implementation_sha256=implementations, numpy_version=np.__version__,
                **({"historical_generator_sha256": None} if archived else {}))


def request(exp, condition, *, generator, source_sha256):
    extra = {}
    if "replay" in condition:
        if set(condition) != {"id", "replay"} or set(condition["replay"]) != set(exp.spec["samples"]):
            raise ValueError("Archived inputs require one bound file per selected sample")
    elif "pair_group" in condition:
        extra["pairing"] = dict(rule=exp.spec["pair_groups"][condition["pair_group"]],
                            members=pairing.members(exp.spec, condition))
    elif (
        set(condition) - {"id", "seed", "operations"}
        or type(condition.get("seed")) is not int
        or condition["seed"] < 0
    ):
        raise ValueError("Invalid input version specification")
    return dict(
        schema=4,
        generator=generator,
        source_sha256=source_sha256,
        **extra,
        reader=reader_identity(exp.dataset["adapter"], reader_type(exp.dataset["adapter"])),
        dataset=exp.dataset,
        samples=exp.spec["samples"],
        split=exp.spec["split"],
        condition=condition,
    )


def version_folder(root, definition):
    return root / (definition["condition"]["id"] + "-" + fingerprint(definition)[:16])


def location(exp, condition):
    pointer = binding_path(exp, condition)
    if pointer.exists():
        return prepared_version(exp, condition)[0]
    # 尚无已发布的版本，允许调用方比较待发布的配置。
    definition = request(exp, condition, generator=generator_identity("replay" in condition), source_sha256=None)
    return version_folder(pointer.parent.parent, definition)


def check_manifest(definition, folder):
    manifest = read(folder / "manifest.json")
    if manifest["request"] != definition:
        raise ValueError(f"Input version mismatch: {folder}")
    validate_manifest_identity(manifest)
    return manifest


def validate_manifest_identity(manifest):
    definition = manifest["request"]
    if (set(manifest["files"]) != set(definition["samples"])
            or fingerprint({s: f["sources"] for s, f in manifest["files"].items()}) != definition["source_sha256"]
            or manifest["identity"] != fingerprint({k: v for k,v in manifest.items() if k != "identity"})):
        raise ValueError(f"Input identity or source mismatch: {definition['condition']['id']}")


def require_common_source(versions):
    sources = {name: manifest["request"]["source_sha256"] for name, (_,manifest) in versions.items()
               if manifest["request"].get("schema", 0) >= 4}
    if len(set(sources.values())) > 1:
        raise ValueError(f"Different source revisions across conditions: {sources}")


def roster_path(exp):
    key = fingerprint(dict(dataset=exp.dataset, split=exp.spec["split"]))
    return exp.directory / "workdir" / "inputs" / "rosters" / (key + ".json")


def resolve_prepared_samples(exp):
    if "samples" not in exp.spec:
        roster = read(roster_path(exp))
        exp.spec["samples"] = checked_samples(roster["samples"])
    check_debug_samples(exp)


def check_debug_samples(exp):
    for stage, names in exp.spec.get("debug", {}).items():
        if set(names).difference(exp.spec["samples"]):
            raise ValueError(f"{stage}: debug sample is outside the requested roster")


def prepare(exp):
    dataset = reader_type(exp.dataset["adapter"])(exp)
    selected = exp.spec.get("samples")
    roster = checked_samples(dataset.samples(exp.spec["split"], selected))
    if selected is not None and selected != roster:
        raise ValueError("Dataset reader changed the explicit sample order")
    exp.spec["samples"] = roster
    check_debug_samples(exp)
    if trace := current.get():
        trace.event("样本清单", f"{exp.spec['split']} · {len(roster)} 个片段 · 校验来源文件")
    print(f"{exp.spec['split']}: {len(roster)} samples")
    sources = {sample: dataset.source_hashes(sample) for sample in roster}
    seen: set[str] = set()
    for cond in exp.spec["conditions"]:
        if cond["id"] in seen:
            continue
        group = pairing.members(exp.spec, cond) if "pair_group" in cond else [cond]
        prepare_group(exp, dataset, group, sources)
        seen.update(c["id"] for c in group)
    if selected is None:
        path = roster_path(exp)
        path.parent.mkdir(exist_ok=True)
        save(path, {"samples": roster})


def binding_path(exp, condition):
    # 预测时使用准备阶段登记的实现，无需打开原始数据。
    definition = request(exp, condition, generator=None, source_sha256=None)
    if "pairing" in definition:
        del definition["condition"]  # 同组成员通过同一个指针原子发布。
    return exp.directory / "workdir" / "inputs" / ".prepared" / (fingerprint(definition) + ".json")


def prepared_version(exp, condition, pointer=None):
    if pointer is None:
        pointer = read(binding_path(exp, condition))
    entry = pointer[condition["id"]]
    definition = request(exp, condition, generator=entry["generator"], source_sha256=entry["source_sha256"])
    folder = version_folder(exp.directory / "workdir" / "inputs", definition)
    verify(folder / "manifest.json", entry["manifest_sha256"])
    return folder, check_manifest(definition, folder)


def prepared_versions(exp):
    snapshots = {}
    versions = {}
    for condition in exp.spec["conditions"]:
        path = binding_path(exp, condition)
        if path not in snapshots:
            snapshots[path] = read(path)
        versions[condition["id"]] = prepared_version(exp, condition, snapshots[path])
    require_common_source(versions)
    return versions


def prepare_group(exp, dataset, group, sources):
    root = exp.directory / "workdir" / "inputs"
    locks = root / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    source_sha = fingerprint(sources)
    generator = generator_identity("replay" in group[0])
    definitions = {c["id"]: request(exp, c, generator=generator, source_sha256=source_sha) for c in group}
    targets = {key: version_folder(root, definition) for key, definition in definitions.items()}
    pointer = binding_path(exp, group[0])
    with FileLock(str(locks / (pointer.stem + ".lock"))):
        if not exp.dataset.get("id") and "replay" not in group[0]:
            try:
                for sample, roles in sources.items():
                    validate_source_roles(sample, roles)
            except ValueError:
                pointer.unlink(missing_ok=True)
                raise
        pending = {}
        for c in group:
            target = targets[c["id"]]
            if not target.exists():
                pending[c["id"]] = target
                continue
            manifest = check_manifest(definitions[c["id"]], target)
            for sample, record in manifest["files"].items():
                if "replay" in c:
                    replay_file(exp, c, sample)
                verify(target / (sample + ".npz"), record["observable"])
                verify(target / "evaluation_only" / (sample + ".npz"), record["truth"])
        if trace := current.get():
            for key in targets.keys() - pending.keys():
                trace.event("缓存复用", f"{key} · 已校验 {len(sources)} 个片段", targets[key])
        if pending:
            try:
                build_versions(exp, dataset, group, pending, definitions, sources)
            except ValueError:
                # Keep immutable archives, but a rejected group must not remain active.
                pointer.unlink(missing_ok=True)
                raise
        pointer.parent.mkdir(exist_ok=True)
        save(pointer, {k: dict(generator=generator, source_sha256=source_sha,
                               manifest_sha256=digest(folder / "manifest.json"))
                       for k, folder in targets.items()})
        for target in targets.values():
            print(target)


def validate_clip(exp, clip, group):
    xy, frames, people = clip.xy, clip.frames, clip.persons
    if (
        xy.ndim != 4
        or xy.shape[-1] != 2
        or xy.dtype.kind not in "fiu"
        or frames.shape != (len(xy),)
        or frames.dtype.kind not in "iu"
        or np.any(np.diff(frames.astype(np.int64)) <= 0)
        or people.shape != (xy.shape[1],)
        or len(np.unique(people)) != len(people)
        or people.dtype.kind not in "iuUS"
    ):
        raise ValueError(f"{clip.name}: invalid coordinate, frame or track alignment")
    if not isinstance(clip.anchor, (int, np.integer)) or isinstance(clip.anchor, bool):
        raise ValueError(f"{clip.name}: expected an integer frame anchor")
    if "frame_offsets" in exp.dataset and not np.array_equal(
        frames, clip.anchor + np.asarray(frame_offsets(exp.dataset))
    ):
        raise ValueError(f"{clip.name}: unexpected native frame IDs")
    if "person_ids" in exp.dataset and list(people) != exp.dataset["person_ids"]:
        raise ValueError(f"{clip.name}: unexpected person order")
    if clip.observed is not None and (
        clip.observed.shape != xy.shape[:-1]
        or clip.observed.dtype != bool
        or np.any(clip.observed & ~observed(xy))
    ):
        raise ValueError(f"{clip.name}: incompatible observed mask")
    valid = observed(xy) if clip.observed is None else clip.observed
    if clip.occupied is not None:
        if clip.occupied.shape != people.shape or clip.occupied.dtype != bool:
            raise ValueError(f"{clip.name}: incompatible occupied mask shape or dtype")
        conflicts = np.flatnonzero(valid.any(axis=(0, 2)) & ~clip.occupied)
        if conflicts.size:
            conditions = ", ".join(
                f"{c['id']} draw {c['draw']}" if "draw" in c else
                f"{c['id']} seed {c['seed']}" if "seed" in c else f"{c['id']} replay" for c in group
            )
            raise ValueError(f"{clip.name}/{conditions}: incompatible occupied slots {conflicts.tolist()}")
    shapes = {
        "ball_xy": (clip.ball, (len(frames), 2)),
        "boxes": (clip.boxes, (*xy.shape[:2], 4)),
        "joint_types": (clip.joint_types, xy.shape[:-1]),
    }
    for model in exp.models:
        for field in set(model["requires"]).intersection(shapes):
            value, shape = shapes[field]
            if value is None or value.shape != shape:
                raise ValueError(f"{clip.name}: {model['id']} requires aligned {field}")


def store_clip(stage, clip, valid, record):
    xy, missing, offset = record.xy, record.missing, record.offset
    sample = clip.name
    unchanged = offset & (xy == clip.xy).all(axis=-1)
    if unchanged.any():
        point = tuple(map(int, np.argwhere(unchanged)[0]))
        raise ValueError(f"{sample}/{stage.name}: unchanged marked offset at {point}")
    if not np.isfinite(xy[offset]).all() or np.any((xy[offset] == 0).all(axis=-1)):
        raise ValueError(f"{sample}/{stage.name}: offset produced an invalid observation")
    obs = valid & ~missing
    occupied = valid.any(axis=(0, 2)) if clip.occupied is None else clip.occupied
    path = stage / (sample + ".npz")
    extra = {
        key: getattr(clip, key)
        for key in ("joint_types", "ball", "boxes")
        if getattr(clip, key) is not None
    }
    np.savez_compressed(
        path,
        xy=xy,
        frames=clip.frames,
        persons=clip.persons,
        anchor=clip.anchor,
        observed=obs,
        occupied=occupied,
        **extra,
    )
    truth = stage / "evaluation_only" / path.name
    np.savez_compressed(
        truth, reference=clip.xy, reference_observed=valid, missing=missing, offset=offset,
        **({"direction": record.direction} if record.direction is not None else {})
    )
    fields = [
        "human_xy",
        "frame_ids",
        "person_ids",
        "observed",
        "occupied",
        *("ball_xy" if k == "ball" else k for k in extra),
    ]
    if trace := current.get():
        trace.injection(stage.name, clip, record)
    return dict(
        observable=digest(path), truth=digest(truth), sources=clip.sources, fields=fields,
        **({"injection": record.audit} if record.audit else {})
    )


def build_versions(exp, dataset, group, pending, definitions, sources):
    root = next(iter(pending.values())).parent
    native = joint_names(exp.dataset)
    names = canonical_names(native)
    with TemporaryDirectory(dir=root) as temp:
        stages = {key: Path(temp) / key for key in pending}
        records: dict[str, dict] = {key: {} for key in pending}
        for stage in stages.values():
            (stage / "evaluation_only").mkdir(parents=True)
        for number, sample in enumerate(exp.spec["samples"], 1):
            clip = normalize(dataset.read(sample), native)
            if clip.name != sample:
                raise ValueError(f"Dataset reader returned {clip.name} for {sample}")
            if clip.sources != sources[sample]:
                raise ValueError(f"Source changed during preparation: {sample}")
            validate_clip(exp, clip, group)
            valid = observed(clip.xy) if clip.observed is None else clip.observed
            if trace := current.get():
                occupied = valid.any(axis=(0, 2)) if clip.occupied is None else clip.occupied
                trace.window(f"{number}/{len(exp.spec['samples'])}  片段 {sample}", clip.frames, clip.persons, names)
                sources_for_log = []
                if exp.dataset["adapter"] == "volleyball_hrnet":
                    sources_for_log = [f"{role}  {path.relative_to(dataset.root)}"
                                       for role, path in dataset.source_paths(sample).items()
                                       if path.is_relative_to(dataset.root)]
                trace.event("数据来源", f"源帧 {clip.frames[0]}–{clip.frames[-1]}", *sources_for_log)
                trace.read(clip.xy, valid, occupied, clip.ball, "X_clean")
            cond = group[0]
            if "pair_group" in cond:
                raw = observed_coordinates(clip.xy, valid)
                for member, record in pairing.draw_group(
                    exp, dataset, group, clip, raw, valid, names
                ):
                    key = member["id"]
                    if key in stages:
                        records[key][sample] = store_clip(stages[key], clip, valid, record)
            else:
                if "replay" in cond:
                    xy, missing, offset = replay_clip(exp, cond, clip, valid)
                    check_inferred_occupancy(valid, missing, clip.occupied, f"{sample}/{cond['id']} replay")
                    xy[~valid & np.isfinite(xy).all(axis=-1)] = 0
                    record = PreparedPerturbation(xy=xy, missing=missing, offset=offset)
                else:
                    seed = independent_seed(exp, dataset, clip, cond)
                    record = perturb_record(
                        clip.xy, cond.get("operations", {}), seed, names, valid,
                        f"{sample}/{cond['id']} seed {cond['seed']}", clip=clip
                    )
                key = cond["id"]
                records[key][sample] = store_clip(stages[key], clip, valid, record)
        for cond in group:
            key = cond["id"]
            if key in stages:
                manifest = dict(request=definitions[key], files=records[key])
                manifest["identity"] = fingerprint(manifest)
                save(stages[key] / "manifest.json", manifest)
        for key, stage in stages.items():
            stage.rename(pending[key])


def load_clip(folder, manifest, sample):
    path = folder / (sample + ".npz")
    verify(path, manifest["files"][sample]["observable"])
    with np.load(path, allow_pickle=False) as data:
        return Clip(
            sample,
            int(data["anchor"]),
            data["frames"],
            data["persons"],
            data["xy"],
            data.get("joint_types"),
            data.get("ball"),
            data.get("boxes"),
            manifest["files"][sample]["sources"],
            data["observed"],
            data["occupied"],
        )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True, type=Path)
    add_options(p)
    checks = p.add_mutually_exclusive_group()
    checks.add_argument("--missing-manifests", dest="stage", action="store_const", const="missing", help="生成独立缺失清单与筛选掩码")
    checks.add_argument("--audit-raw", dest="stage", action="store_const", const="raw", help="核验研究划分与原始数据")
    checks.add_argument("--table21", dest="stage", action="store_const", const="table21", help="核验原始统计、训练估权中心与偏移计划")
    checks.add_argument("--weight-evidence", dest="stage", action="store_const", const="weights", help="仅训练人体的六档分位与逐视频留一证据")
    checks.add_argument("--weight-decision", dest="stage", action="store_const", const="decision", help="核对训练证据与 B2 人工决定")
    checks.add_argument("--weight-validation", dest="stage", action="store_const", const="validation", help="按已确认的数值阈值单独复核验证集")
    checks.add_argument("--offset-manifests", dest="stage", action="store_const", const="offsets", help="核验共同池、选点与短缺")
    checks.add_argument(
        "--offset-inputs",
        dest="stage",
        action="store_const",
        const="paired",
        help="Verify 合成候选的七档方向和 C3–C13 配对输入",
    )
    checks.add_argument(
        "--check-c14",
        dest="stage",
        action="store_const",
        const="c14",
        help="验证集整窗缺失专项",
    )
    for action in ("replay", "reuse", "regenerate"):
        checks.add_argument(
            "--" + action,
            type=Path,
            metavar="RECEIPT",
            help="按已核验的合成输入回执执行 " + action,
        )
    checks.add_argument(
        "--recover",
        type=Path,
        nargs="+",
        metavar="RECEIPT",
        help="按独立基准核对并恢复同版 Verify 工作副本",
    )
    p.add_argument(
        "--approved-weights", help="仅供 Verify 合成权重升级，需明确给定新文件摘要"
    )
    checks.add_argument(
        "--plan-batch",
        type=Path,
        metavar="REQUEST",
        help="预览请求的输入范围与去重目标",
    )
    checks.add_argument(
        "--verify-batch",
        type=Path,
        metavar="REQUEST",
        help="复核并登记合成 Verify 输入批次",
    )
    checks.add_argument(
        "--restore-batch",
        type=Path,
        metavar="REQUEST",
        help="从同版明细复算并恢复已登记的 Verify 批次汇总",
    )
    args = p.parse_args(argv)
    # 批次入口在创建回执后获取同一把锁，配置解析失败也能单独留证。
    if args.verify_batch or args.plan_batch or args.restore_batch:
        from .batch import execute as run_batch

        if args.approved_weights is not None:
            p.error("--approved-weights 只用于 --recover")

        return run_batch(
            args.experiment,
            args.verify_batch or args.plan_batch or args.restore_batch,
            bool(args.plan_batch),
            bool(args.restore_batch),
            command=["atsr-inputs", *argv] if argv is not None else None,
        )
    if (
        args.stage
        or args.recover
        or args.replay
        or args.reuse
        or args.regenerate
    ):
        from .research import verify_guard

        try:
            with verify_guard(args.experiment, args.stage):
                return research_action(args)
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            p.error(str(exc))
    if args.approved_weights is not None:
        p.error("--approved-weights 只用于 --recover")
    with terminal(args) as trace:
        if trace:
            trace.event("加载配置", args.experiment)
        exp = Experiment.read(args.experiment)
        if trace:
            trace.configuration(exp)
        prepare(exp)


def research_action(args):
    if args.recover:
        from .recovery import execute

        return execute(args.experiment, args.recover, args.approved_weights)
    if args.approved_weights is not None:
        raise ValueError("--approved-weights 只用于 --recover")
    for action in ("replay", "reuse", "regenerate"):
        if ref := getattr(args, action):
            from .verify_replay import execute

            return execute(args.experiment, ref, action)
    from .research import prepare_research

    prepare_research(args.experiment, args.stage)


if __name__ == "__main__":
    main()
