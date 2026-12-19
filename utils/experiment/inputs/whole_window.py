"""C14 验证集专项。抽中整组，检查原槽位，再由可观测输入走实际修复和特征路径。"""

from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock
import numpy as np

from utils.io import read, save, sha
from .build import fingerprint
from .manifests import PART_JOINTS, PART_NAMES, mask_context, original_id, publish, registered_mask, totals
from .streams import research_stream


class Exhausted(ValueError):
    def __init__(self, attempts):
        self.attempts = attempts
        super().__init__("C14 attempts exhausted")


def whole_window(clip, key, seed):
    slots = np.flatnonzero(clip.occupied).tolist()
    pool = [(m, p) for p in range(len(PART_NAMES)) for m in slots]
    attempts: list[dict] = []
    mask = np.zeros_like(clip.observed)
    regions: list[dict] = []
    if slots:
        for attempt in range(1, 513):
            selected = research_stream(seed, key, attempt=attempt).choice(
                len(pool), len(slots), replace=False
            )
            mask.fill(False)
            regions = []
            for index in selected:
                m, p = pool[index]
                area = (slice(None), m, PART_JOINTS[p])
                mask[area] = clip.observed[area]
                regions.append(
                    dict(slot=m, part=PART_NAMES[p], start=0, length=len(mask), added=int(mask[area].sum()))
                )
            lost = np.flatnonzero(clip.occupied & ~(clip.observed & ~mask).any((0, 2))).tolist()
            attempts.append(dict(attempt=attempt, lost=lost, regions=regions))
            if not lost:
                break
        else:
            raise Exhausted(attempts)
    item = dict(
        **key,
        seed=seed,
        slots=slots,
        observations=int(clip.observed.sum()),
        regions=regions,
        skipped=not slots,
        attempt_count=len(attempts),
        attempts=attempts,
        retries=max(0, len(attempts) - 1),
        added=np.argwhere(mask.transpose(1, 2, 0)).tolist(),
    )
    item["miss_id"] = fingerprint(item)
    return item, mask


def inspect_input(artifacts, output, clip, mask, check):
    path = artifacts / output["observable"]
    if sha(path) != output["files"]["observable"]:
        raise ValueError("Changed C14 input")
    with np.load(path, allow_pickle=False) as f:
        xy, obs, occupied, ball = f["xy"], f["observed"], f["occupied"], f["ball"]
        if (
            not np.array_equal(obs, clip.observed & ~mask)
            or not np.array_equal(occupied, clip.occupied)
            or not np.array_equal(occupied, obs.any((0, 2)))
            or not np.array_equal(f["frames"], clip.frames)
            or not np.array_equal(f["persons"], clip.persons)
            or not np.array_equal(ball, clip.ball)
            or np.any(xy[mask])
            or not np.array_equal(xy[~mask], clip.xy[~mask])
        ):
            raise ValueError("C14 source or fixed slots mismatch")
    info, arrays = check(xy, obs, occupied, ball)
    if np.any(mask & ~arrays["no_endpoints"]):
        raise ValueError("C14 added point with endpoint")
    folder = artifacts / "Verify" / "c14" / "traces"
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder) as tmp:
        np.savez_compressed(tmp, **arrays)
        tmp.flush()
        digest = sha(tmp.name)
        dest = folder / (digest + ".npz")
        try:
            dest.hardlink_to(tmp.name)
        except FileExistsError:
            if sha(dest) != digest:
                raise ValueError(f"Damaged trace {dest}")
    return dict(**info, detail=str(dest.relative_to(artifacts)), sha256=digest)


def window_totals(originals, manifests, failures, inputs, verified):
    """每轮保留完整计划分母，拒绝的组合只进入尝试记录。"""
    by_id = {r["source_id"]: r for r in originals}
    failed = []
    for error in failures:
        counts = by_id[error["source_id"]]["slots"]
        failed.append(
            dict(
                split=error["split"],
                purpose=error["purpose"],
                draw=error["draw"],
                observations=sum(counts),
                slots=[m for m, n in enumerate(counts) if n],
                regions=[],
                added=[],
                retries=error.get("retries", 0),
                skipped=False,
            )
        )
    rows = totals(manifests + failed)
    for row in rows:
        batch = [r for r in failed if (r["split"], r["draw"]) == (row["split"], row["draw"])]
        row.update(
            complete=not batch,
            failed=len(batch),
            failed_retries=sum(r["retries"] for r in batch),
            successful_clips=row["clips"] - len(batch),
        )
        if batch:
            row.update(rate=None, selected_rate=None)
        if verified:
            row["pad_skipped"] = sum(
                x["trace"]["pad_skipped"]
                for x in inputs
                if (x["split"], x["draw"]) == (row["split"], row["draw"])
            )
    return rows


def prepare_c14(source, options, directory, artifacts, check):
    if (
        options["mode"] != "Verify"
        or (check is not None and options["splits"] != ["validation"])
        or (check is None and not source.synthetic)
        or options.get("conditions", ["C14"]) != ["C14"]
    ):
        raise ValueError(
            "C14 requires Verify, validation for the special check or a synthetic generation fixture"
        )
    op, generation, store, config, implementation = mask_context(source, options, directory, artifacts)
    implementation["whole_window.py"] = sha(Path(__file__))
    claim = store / "protocols" / (fingerprint([source.synthetic, config["version"], "Part-20f"]) + ".json")
    with FileLock(str(claim) + ".lock"):
        if claim.exists() and read(claim) != implementation:
            raise ValueError("C14 generator version mismatch")
        if not claim.exists():
            save(claim, implementation)
    inputs, manifests, originals, failures = [], [], [], []
    for split, video, clip in source.clips():
        if clip.observed.shape != (20, 12, 17):
            raise ValueError(f"{clip.name}: C14 requires 20 frames, 12 slots and 17 joints")
        source_id = original_id(source, split, video, clip)
        base = dict(
            protocol=config["version"],
            data=source.version,
            split=split,
            video=video,
            anchor=clip.anchor,
            source_id=source_id,
            synthetic=source.synthetic,
        )
        originals.append(
            dict(
                **base,
                frames=clip.frames.tolist(),
                persons=clip.persons.tolist(),
                slots=clip.observed.sum((0, 2)).tolist(),
                sources=clip.sources,
            )
        )
        for draw, seed in enumerate(config["seeds"], 1):
            key = dict(**base, draw=draw, purpose="Part-20f")
            try:
                item, mask = registered_mask(store, clip, key, seed, op, generation, whole_window)
                output = publish(artifacts, "Verify", clip, mask)
                if check is not None:
                    output["trace"] = inspect_input(artifacts, output, clip, mask, check)
            except Exhausted as exc:
                counts = Counter(str(slot) for a in exc.attempts for slot in a["lost"])
                failures.append(
                    dict(
                        **key,
                        seed=seed,
                        reason="attempts_exhausted",
                        attempts=exc.attempts,
                        lost_counts=dict(counts),
                        attempt_count=len(exc.attempts),
                        retries=len(exc.attempts) - 1,
                    )
                )
                continue
            except (OSError, ValueError) as exc:
                failures.append(dict(**key, seed=seed, reason="check_failed", error=str(exc)))
                continue
            binding = dict(
                **base, draw=draw, seed=seed, condition="C14", miss_id=item["miss_id"], screening=[]
            )
            inputs.append(dict(**binding, input_id=fingerprint(binding), state="verification_only", **output))
            manifests.append(item)
    inputs.sort(key=lambda x: (x["video"], x["anchor"], x["draw"]))
    manifests.sort(key=lambda x: (x["video"], x["anchor"], x["draw"]))
    rows = window_totals(originals, manifests, failures, inputs, check is not None)
    briefs = []
    for m in manifests:
        path = store / "manifests" / (m["miss_id"] + ".json")
        briefs.append(
            dict(
                **{k: v for k, v in m.items() if k != "added"},
                added_count=len(m["added"]),
                detail=str(path.relative_to(artifacts)),
                sha256=sha(path),
            )
        )
    return dict(
        ok=not failures,
        failures=failures,
        synthetic=source.synthetic,
        protocol=config,
        generator=implementation,
        originals=originals,
        inputs=inputs,
        manifests=briefs if check is not None else manifests,
        totals=rows,
        special=dict(
            state="not_run" if check is None else ("incomplete" if failures else "passed"),
            quantitative_versions=0,
            expected=3 * len(originals),
            checked=len(inputs) if check is not None else 0,
            validation_evidence=check is not None and not source.synthetic and not failures,
        ),
    ), generation
