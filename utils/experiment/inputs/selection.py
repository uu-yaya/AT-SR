"""P0 选点核验。先固定原始计划与共同池，随后按组生成有序清单。"""

from pathlib import Path

from filelock import FileLock
import numpy as np

from utils.io import read, save, sha
from utils.readers import anatomy
from .build import fingerprint
from .manifests import OFFSETS, SCREENING, content, mask_context, original_id, read_binding, registered_mask
from .offset import ordered_positions
from .population import population, offset_plan
from .streams import research_stream


LIMIT = 512


def segment_bounds(mask):
    """轴顺序为槽位、关节、窗口帧。相邻轨迹或隔着缺帧的段不能合并。"""
    edges = np.diff(mask.astype(np.int8), axis=-1, prepend=0, append=0)
    m, j, start = np.where(edges == 1)
    end = np.where(edges == -1)[2]
    length = end - start
    return dict(
        lower=int(((length + 2) // 3).sum()),
        upper=int(((length + 1) // 2).sum()),
        segments=np.column_stack((m, j, start, length)).tolist(),
    )


def check_weights(data, nj):
    if (
        set(data) != {"version", "weights"}
        or not isinstance(data["version"], str)
        or not data["version"].strip()
        or not isinstance(data["weights"], list)
        or any(type(w) not in (int, float) for w in data["weights"])
    ):
        raise ValueError("Expected a named Verify fixture weight vector")
    weights = np.array(data["weights"], dtype=float)
    if (
        weights.shape != (nj,)
        or np.any(weights < 0)
        or not np.isfinite(weights).all()
        or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Invalid joint weights")
    return weights


def step_probabilities(available, points, weights, trace):
    """按本次尝试内的剩余位置复算各步条件概率，包含最终作废的尝试。"""
    remaining = available.copy()
    counts = remaining.sum((0, 2))
    mass = np.ones(available.shape[1]) if weights is None else weights
    probs, steps = [], []
    for m, j, t in points:
        if not remaining[m, j, t]:
            raise ValueError(f"Selected unavailable or adjacent point {(m, j, t)}")
        if trace:
            positions = np.argwhere(remaining)
            steps.append(
                dict(
                    positions=positions.tolist(),
                    probabilities=(mass[positions[:, 1]] / (counts @ mass)).tolist(),
                )
            )
        probs.append(float(mass[j] / (counts @ mass)))
        segment = remaining[m, j, t - 1 : t + 2]
        counts[j] -= segment.sum()
        segment[:] = False
    return probs, remaining, steps


def select(eligible, masks, plan, key, seed, weights, stream=research_stream, *, trace=False):
    """eligible 与两张掩码按帧、槽位、关节传入，返回有序的槽位、关节、帧。"""
    if len(masks) != 2 or any(m.shape != eligible.shape or m.dtype != bool for m in masks):
        raise ValueError("Expected two aligned screening masks")
    common = (eligible & ~(masks[0] | masks[1])).transpose(1, 2, 0)
    available = common if weights is None else common & (weights[None, :, None] > 0)
    bounds = segment_bounds(available)
    n = plan["N"]
    out = dict(
        **plan,
        group="uniform" if weights is None else "weighted",
        pool=dict(size=int(common.sum()), members=content(common)),
        available=int(available.sum()),
        bounds=bounds,
        attempts=[],
        points=[],
        max_selected=0,
    )
    if weights is not None:
        out.update(positive=int(available.sum()), excluded_zero=int(common.sum() - available.sum()))
    if not n:
        out.update(state="skipped", shortage=0)
    elif n > bounds["upper"]:
        out.update(state="impossible", shortage=n - bounds["upper"])
    else:
        for attempt in range(1, LIMIT + 1):
            rng = stream(seed, key, attempt=attempt)
            points = ordered_positions(available, out["group"], rng, weights, n, 2, allow_short=True)
            probs, left, steps = step_probabilities(available, points, weights, trace)
            ordered = [list(point) for point in points]
            actual = len(ordered)
            out["max_selected"] = max(out["max_selected"], actual)
            record = dict(attempt=attempt, order=ordered, conditional=probs, shortage=n - actual)
            if trace:
                record["steps"] = steps
            out["attempts"].append(record)
            if actual == n:
                record["state"] = "accepted"
                out.update(state="selected", points=ordered, shortage=0)
                break
            if n <= bounds["lower"] or left.any():
                record.update(state="inconsistent", remaining=np.argwhere(left).tolist())
                out.update(state="inconsistent", shortage=n - actual)
                break
            record["state"] = "order_shortfall"
        else:
            out.update(state="attempts_exhausted", shortage=n - out["max_selected"])
    count = len(out["attempts"])
    out.update(
        attempt_count=count,
        retries=max(0, count - 1),
        actual=len(out["points"]),
        actual_rate=len(out["points"]) / plan["e"]
        if plan["e"] and out["state"] in ("skipped", "selected")
        else None,
    )
    out["selected_by_joint"] = np.bincount(
        [point[1] for point in out["points"]], minlength=available.shape[1]
    ).tolist()
    return out


def registered_selection(root, binding, operation, generate, generation):
    """沿用缺失清单的登记方式，按筛选清单与本组依赖复取。"""
    index = root / "bindings" / (fingerprint(binding) + ".json")
    index.parent.mkdir(parents=True, exist_ok=True)
    records = root / "manifests"
    records.mkdir(parents=True, exist_ok=True)
    with FileLock(str(index) + ".lock"):
        previous = read_binding(index, "off_id")
        if previous is not None:
            path = records / (previous["off_id"] + ".json")
            if not path.resolve().is_relative_to(records) or sha(path) != previous["sha256"]:
                raise ValueError(f"Damaged selection {path}")
            old = read(path)
            if (
                any(old[k] != v for k, v in binding.items())
                or old["off_id"] != previous["off_id"]
                or fingerprint({k: v for k, v in old.items() if k != "off_id"}) != old["off_id"]
            ):
                raise ValueError(f"Offset identity mismatch {path}")
            if operation == "resume":
                generation["selections_reused"] += 1
                return old
        item = dict(**binding, **generate())
        generation["selections_generated"] += 1
        if item["state"] not in ("skipped", "selected"):
            return item
        item["off_id"] = fingerprint(item)
        if previous is not None and old != item:
            raise ValueError(f"Regenerated selection differs at {index}")
        path = records / (item["off_id"] + ".json")
        if path.exists() and read(path) != item:
            raise ValueError(f"Selection conflict at {path}")
        if not path.exists():
            save(path, item)
        if previous is None:
            save(index, dict(off_id=item["off_id"], sha256=sha(path)))
        return item


def summarize_selections(items):
    """每组每轮按原片段计数，失败尝试不进入实际入选分布。"""
    batches: dict[tuple, list] = {}
    for item in items:
        batches.setdefault((item["split"], item["group"], item["draw"]), []).append(item)
    for (split, group, draw), batch in sorted(batches.items()):
        if len({(b["video"], b["anchor"]) for b in batch}) != len(batch):
            raise ValueError("Duplicate ordered selection in the same group")
        counts = np.sum([b["selected_by_joint"] for b in batch], axis=0)
        total = int(counts.sum())
        complete = all("off_id" in b for b in batch)
        freq = (counts / total).tolist() if total and complete else None
        e = sum(b["e"] for b in batch)
        row = dict(
            split=split,
            group=group,
            draw=draw,
            complete=complete,
            clips=len(batch),
            failures=sum("off_id" not in b for b in batch),
            e=e,
            N=sum(b["N"] for b in batch),
            actual=total,
            actual_rate=total / e if e and complete else None,
            selected_by_joint=counts.tolist(),
            proportions=freq,
            retries=sum(b["retries"] for b in batch),
        )
        if group == "weighted":
            row["tvd"] = (
                None if freq is None else float(np.abs(np.asarray(freq) - batch[0]["weights"]).sum() / 2)
            )
        yield row


def selection_population(clip, names):
    if clip.observed.shape[::2] != (20, len(names)):
        raise ValueError("Unexpected skeleton layout")
    return population(clip.xy, clip.observed, names)


def prepare_selections(source, options, directory, artifacts, names, *, binding=None):
    requested = options["conditions"]
    if (
        not isinstance(requested, list)
        or not requested
        or set(requested) - OFFSETS
        or len(requested) != len(set(requested))
    ):
        raise ValueError("Offsets require unique conditions C3 through C13")
    conditions = sorted(requested, key=lambda c: int(c[1:]))
    groups = {}
    if set(requested) - {"C13"}:
        if source.synthetic:
            if "fixture_weights" not in options or binding is not None:
                raise ValueError("Only registered synthetic weights in Verify, real weighted inputs require B2")
            path = directory / options["fixture_weights"]
            fixture = read(path)
            weights = check_weights(fixture, len(names))
            dependency = dict(weight_version=fixture["version"], weight_sha256=sha(path), weights=weights.tolist())
        else:
            if binding is None or "fixture_weights" in options or options["mode"] != "Verify":
                raise ValueError("Registered offsets require verified B2")
            weights = check_weights(dict(version=binding["weight_version"], weights=binding["weights"]),len(names))
            dependency = binding
        groups["weighted"] = weights, dependency
    if "C13" in requested:
        groups["uniform"] = (None, {})
    if "selection_probe" in options:
        from .selection_probe import prepare_probe

        group, (vector, dependency) = next(iter(groups.items()))
        result, counts = prepare_probe(source, options, directory, names, group, vector, dependency)
        result["generator"] = {
            f: sha(Path(__file__).with_name(f))
            for f in ("selection.py", "offset.py", "population.py", "selection_probe.py", "streams.py")
        }
        return result, counts
    op, generation, store, config, implementation = mask_context(source, options, directory, artifacts)
    generation.update(selections_generated=0, selections_reused=0)
    target = store.parent / "offsets"
    implementation.update(
        {
            p.name: sha(p)
            for p in [
                Path(__file__),
                Path(anatomy.__file__),
                Path(__file__).with_name("population.py"),
                Path(__file__).with_name("offset.py"),
            ]
        }
    )
    registration = target / "protocols" / (fingerprint([source.synthetic, config["version"]]) + ".json")
    registration.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(registration) + ".lock"):
        if registration.exists() and read(registration) != implementation:
            raise ValueError("Selection generator differs from the registered implementation")
        if not registration.exists():
            save(registration, implementation)
    selections, inputs, originals = [], [], []
    for split, video, clip in source.clips():
        p = selection_population(clip, names)
        identity = original_id(source, split, video, clip)
        base = dict(
            data=source.version,
            split=split,
            video=video,
            anchor=clip.anchor,
            source_id=identity,
            synthetic=source.synthetic,
            protocol=config["version"],
        )
        plan = offset_plan(p["H"], p["E"])
        originals.append(
            dict(
                **base,
                **plan,
                frames=clip.frames.tolist(),
                persons=clip.persons.tolist(),
                sources=clip.sources,
                scale_px=p["scale"].tolist(),
                E=np.argwhere(p["E"].transpose(1, 2, 0)).tolist(),
            )
        )
        for draw, seed in enumerate(config["seeds"], 1):
            k = dict(**base, draw=draw)
            screens = [
                registered_mask(store, clip, dict(**k, purpose=purpose), seed, op, generation)
                for purpose in SCREENING
            ]
            ids = [item["miss_id"] for item, _ in screens]
            masks = [mask for _, mask in screens]
            for group, (vector, dependency) in groups.items():
                key = dict(**k, purpose=group + "-points")
                binding = dict(
                    **key,
                    seed=seed,
                    screening=ids,
                    eligible=content(p["E"]),
                    generator=fingerprint(implementation),
                    **dependency,
                )

                def generate():
                    return select(p["E"], masks, plan, key, seed, vector)

                item = registered_selection(target, binding, op, generate, generation)
                selections.append(item)
                for condition in conditions:
                    if (condition == "C13") == (group == "uniform"):
                        inputs.append(
                            dict(
                                **k,
                                condition=condition,
                                screening=ids,
                                off_id=item.get("off_id"),
                                state="awaiting_direction" if "off_id" in item else "blocked",
                            )
                        )
    originals.sort(key=lambda r: (r["split"], r["video"], r["anchor"]))
    selections.sort(key=lambda r: (r["split"], r["video"], r["anchor"], r["draw"], r["group"]))
    inputs.sort(key=lambda r: (r["split"], r["video"], r["anchor"], r["draw"], int(r["condition"][1:])))
    return dict(
        ok=all("off_id" in s for s in selections),
        synthetic=source.synthetic,
        protocol=config,
        generator=implementation,
        originals=originals,
        inputs=inputs,
        selections=selections,
        totals=list(summarize_selections(selections)),
    ), generation
