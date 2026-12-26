"""原生 WS-41 验证名册。分离检测输入与扰动清单，权重迁移单用随机域。"""

from types import SimpleNamespace
from pathlib import Path
import json
import platform
import subprocess
import numpy as np

from utils.experiment.inputs import manifests, selection, paired_checks
from utils.experiment.inputs.population import population, offset_plan
from utils.experiment.inputs.streams import research_stream
from utils.experiment.nba.perturb import _angles
from utils.experiment.volleyball_weak.archive import DATA
from utils.experiment.volleyball_weak.native import read_clip
from utils.experiment.volleyball_weak.roster import register
from utils.readers.anatomy import COCO
from utils.io import need, save, read, sha, bits, observed, now
from ws_trace import table, plan
from ws_validation import ROOT, EXPERIMENT, POLICY, SAMPLING, VERSIONS, paths, protocol


def part(clip, key, seed):
    key = dict(key, purpose="Part-5f")
    mask = np.zeros_like(clip.observed)
    slots = np.flatnonzero(clip.occupied)
    zones = []
    if len(slots):
        order = research_stream(seed, key).choice(
            len(slots) * 5, len(slots), replace=False
        )
        for ix in order:
            p, r = divmod(int(ix), len(slots))
            m = int(slots[r])
            t = int(
                research_stream(seed, key, position=[m, p]).integers(len(mask) - 5 + 1)
            )
            region = (slice(t, t + 5), m, manifests.PART_JOINTS[p])
            mask[region] = clip.observed[region]
            zones.append([m, p, t])
    return mask, np.array(zones, dtype=np.int16).reshape(-1, 3)


def positions(clip, pop, plan0, key, seed, group, weights, masks):
    # 迁移只改变选点权重。其随机流使用 WS 独立域，不借用 NBA 数据标识。
    if group == "fs_p999":
        key = dict(key, protocol=key["protocol"] + "/fs-transfer")
    name = "uniform" if group == "position_uniform" else "weighted"
    w = None if name == "uniform" else np.asarray(weights[group]["weights"], np.float64)
    sel = selection.select(
        pop["E"], masks, plan0, dict(key, purpose=name + "-points"), seed, w
    )
    need(
        sel["actual"] == plan0["N"]
        and sel["state"] in ("selected", "skipped")
        and sel["retries"] == 0,
        f"Shortage/retry: {clip.name} {group}",
    )
    sel["weights"] = w
    paired_checks.check_selection(clip, pop, sel, masks)
    pts = np.asarray(sel["points"], np.int16).reshape(-1, 3)
    angles, unit, retries = _angles(
        clip.xy, pop["scale"], pts, dict(key, purpose=name + "-directions", seed=seed)
    )
    cond = sel["attempts"][-1]["conditional"] if len(pts) else []
    return pts, unit, angles, np.asarray(cond), retries


def one(xy, sid, cfg, weights):
    obs = observed(xy)
    clip = SimpleNamespace(xy=xy, observed=obs, occupied=obs.any(axis=(0, 2)), name=sid)
    pop = population(xy, obs, COCO)
    plan0 = offset_plan(pop["H"], pop["E"])
    dest = np.empty((len(VERSIONS), *xy.shape), dtype=np.float64)
    dest[0] = xy
    target = np.zeros((len(VERSIONS), 37, 12, 17), bool)
    info = dict(domain=obs[2:-2], truth=target, scale=pop["scale"])
    records = []
    video, anchor = sid.split("-")
    for draw, seed in enumerate(cfg["seeds"], 1):
        key = dict(
            protocol=cfg["schema"],
            data=cfg["domain"],
            split="validation",
            video=video,
            anchor=int(anchor),
            draw=draw,
        )
        _, rand = manifests.manifest(clip, dict(key, purpose="Rand"), seed)
        region, zones = part(clip, key, seed)
        common = pop["E"] & ~(rand | region)
        info.update({f"rand{draw}": rand, f"part{draw}": region, f"zones{draw}": zones})
        for group in SAMPLING:
            pts, units, angles, cond, retries = positions(
                clip, pop, plan0, key, seed, group, weights, [rand, region]
            )
            m, j, t = pts.T
            need(
                common[t, m, j].all()
                and np.allclose(np.linalg.norm(units, axis=1), 1, rtol=0, atol=3e-16),
                "Invalid positions or directions",
            )
            for k, c in enumerate(("C3", "C4"), 1):
                idx = VERSIONS.index((group, c, draw))
                target[idx, t - 2, m, j] = True
                out = dest[idx]
                out[:] = xy
                out[t, m, j] += (k * pop["scale"][m, None]) * units
                changed = (xy != out).any(axis=-1)
                need(
                    np.array_equal(observed(out), obs)
                    and changed.sum() == plan0["N"]
                    and np.array_equal(changed[2:-2], target[idx]),
                    "Offset mask mismatch",
                )
            label = f"{group}_{draw}"
            for n, v in dict(
                points=pts,
                unit=units,
                angle=angles,
                prob=cond,
                retries=json.dumps(retries),
            ).items():
                info[label + "_" + n] = v
            records.append(
                dict(
                    sample_id=sid,
                    sampling=group,
                    draw=draw,
                    seed=seed,
                    eligible=plan0["e"],
                    planned=plan0["N"],
                    actual=len(pts),
                    pool=int(common.sum()),
                    pool_sha256=bits(common),
                    points_sha256=bits(pts),
                    directions_sha256=bits(units),
                    direction_retries=len(retries),
                )
            )
    return dest, info, records


def run(work):
    cfg = protocol()
    base = EXPERIMENT / "workdir" / plan()["input_run"]
    roster, members = register(base / "import")
    val = roster["validation"]
    need(
        len(set(val)) == len(val) == cfg["clips"]
        and len({s.split("-")[0] for s in val}) == cfg["videos"]
        and not set(val).intersection(roster["train"] + roster["test"]),
        "Invalid splits",
    )
    weights = read(POLICY)["arms"]
    deps = [
        Path(__file__).resolve(),
        ROOT / "utils/experiment/nba/perturb.py",
        ROOT / "utils/readers/anatomy.py",
        *(ROOT / "utils/experiment/inputs").glob("*.py"),
        *(ROOT / "utils/experiment/volleyball_weak").glob("*.py"),
        ROOT / "models/mpgcn/reader/pose_reassign.py",
    ]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in deps}
    work.mkdir(parents=True)
    for d in ("public", "truth"):
        (work / d).mkdir()
    save(work / "protocol.json", cfg)
    public, private, pairs = [], [], []
    for i, sid in enumerate(val):
        raw = read_clip(DATA, *sid.split("-"), hashes=members)
        xy = raw.pose[..., :2].astype(np.float64)
        dest, info, records = one(xy, sid, cfg, weights)
        inp = work / "public" / f"{i:04d}.npy"
        truth = work / "truth" / f"{i:04d}.npz"
        with inp.open("xb") as f:
            np.save(f, dest, allow_pickle=False)
        with truth.open("xb") as f:
            np.savez(f, **info)
        public.append(dict(index=i, sha256=sha(inp)))
        private.append(
            dict(
                index=i,
                sample_id=sid,
                xy_sha256=bits(xy),
                pose_sha256=bits(raw.pose),
                ids_sha256=bits(raw.ids),
                ball_sha256=bits(raw.ball),
                sha256=sha(truth),
            )
        )
        pairs.extend(records)
        if i % 50 == 0 or i == len(val) - 1:
            print(now(), i + 1, len(val), flush=True)
    need(
        all(sha(ROOT / p) == h for p, h in hashes.items()) and cfg == protocol(),
        "Code changed",
    )
    for name, rows in (("public", public), ("private", private), ("pairs", pairs)):
        table(work / (name + ".csv"), rows)
    save(
        work / "inputs.json",
        dict(
            time=now(),
            split="validation",
            labels=False,
            clips=len(val),
            pairs=len(pairs),
            positions=sum(r["actual"] for r in pairs),
            sources=hashes,
            python=platform.python_version(),
            git_head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
            ).strip(),
            files={
                k: sha(work / k)
                for k in ("protocol.json", "public.csv", "private.csv", "pairs.csv")
            },
        ),
    )


if __name__ == "__main__":
    run(paths()[0])
