"""C14 局部评分。先逐片段重放封存结果，再核对扰动清单、原始参照与分母。"""

import argparse
from collections import Counter
from importlib import import_module
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from mpgcn.dataset.atsr_feeders.volleyball_weak import build_features
from utils.experiment.inputs.build import fingerprint
from utils.experiment.inputs.manifests import PART_NAMES
from utils.experiment.inputs.streams import domain_words
from utils.io import need, read, observed, save, sha, verify_files, now
from utils.readers.anatomy import COCO, torso_scales

ws = "experiments.volleyball-weak"
s = import_module(ws + ".official.c14_seal")
endpoint = import_module(ws + ".recovery.endpoint_check")
feature = import_module(ws + ".recovery.feature_check")
FILES = ("ofmr_rounds.csv", "ofmr_summary.csv", "rmfm_rounds.csv", "rmfm_summary.csv")


def check_seal():
    receipt = read(s.OUT / "seal.json")
    need(
        all(receipt[k] == v for k, v in s.SCOPE.items())
        and receipt["schema"] == "atsr.ws41.local.c14.seal.v1"
        and receipt["methods"] == ["w/o RMFM", "AT-SR-W"]
        and receipt["sources"] == s.hashes([Path(s.__file__)])
        and receipt["inputs"] == sha(s.WORK / "inputs.csv")
        and receipt["sealed"] == sha(s.WORK / "sealed.csv"),
        "C14 seal mismatch",
    )
    return sha(s.OUT / "seal.json")


def replay_draw(obs, raw, key, draw, cfg):
    """按原始槽位和五部位的笛卡尔积独立复播全部抽样尝试。"""
    video, anchor = key.split("-")
    rng, missing = cfg["rng"], cfg["missing"]
    seed = cfg["seeds"][draw - 1]
    slots = np.flatnonzero(obs.any((0, 2))).tolist()
    attempts, regions = [], []
    mask = np.zeros_like(obs)
    pool = [(m, name) for name in PART_NAMES for m in slots]
    domain = [
        rng["protocol"],
        rng["data"],
        "test",
        video,
        int(anchor),
        draw,
        "Part-41f",
    ]
    if slots:
        for attempt in range(1, missing["whole_window_max_attempts"] + 1):
            words = domain_words([*domain, attempt, None])
            selected = np.random.Generator(np.random.PCG64([seed, *words])).choice(
                len(pool), len(slots), replace=False
            )
            regions = []
            mask.fill(False)
            for ix in selected:
                slot, part = pool[ix]
                joints = missing["parts"][part]
                mask[:, slot, joints] = obs[:, slot, joints]
                regions.append(
                    dict(
                        slot=slot,
                        part=part,
                        start=0,
                        length=41,
                        added=int(mask[:, slot, joints].sum()),
                    )
                )
            lost = [m for m in slots if not (obs[:, m] & ~mask[:, m]).any()]
            attempts.append(dict(attempt=attempt, lost=lost, regions=regions))
            if not lost:
                break
        else:
            raise ValueError("C14 redraw exhausted")
    need(
        np.array_equal(observed(raw), obs & ~mask)
        and not (mask.any(0) & observed(raw).any(0)).any(),
        "Wrong C14 missingness",
    )
    rec = dict(
        protocol=rng["protocol"],
        data=rng["data"],
        split="test",
        video=video,
        anchor=int(anchor),
        draw=draw,
        purpose="Part-41f",
        seed=seed,
        slots=slots,
        observations=int(obs.sum()),
        regions=regions,
        skipped=not slots,
        attempt_count=len(attempts),
        attempts=attempts,
        retries=max(0, len(attempts) - 1),
    )
    rec["miss_id"] = fingerprint(
        dict(rec, added=np.argwhere(mask.transpose(1, 2, 0)).tolist())
    )
    return mask, rec


def gaps(raw, rec):
    """将稀疏缺口记录扩展为只供双向扫描校验的密集掩码。"""
    idx = rec["idx"]
    need(
        (idx[:, 0] == 0).all()
        and np.array_equal(idx[:, 1:], np.argwhere(rec["explicit_missing"])),
        "C14 missing index mismatch",
    )
    where = tuple(idx[:, 1:].T)
    filled = np.zeros_like(rec["observed"])
    filled[where] = rec["written"]
    sides = {}
    for name in ("left", "right"):
        side = np.full_like(filled, -1, dtype=np.int16)
        side[where] = rec[name]
        sides[name] = side
    state = {
        **sides,
        "written": filled,
        "explicit_missing": rec["explicit_missing"],
        "remaining": rec["M_remain"],
        "post_valid": rec["post_valid"],
        "input_fill": rec["coordinates"],
        "coordinates": rec["coordinates"],
    }
    need(
        not rec["alarm"].any()
        and not rec["accepted"].any()
        and np.array_equal(rec["after_offsets"], raw),
        "Unexpected offset update in C14",
    )
    err = endpoint.check(
        raw[None],
        rec["after_offsets"][None],
        rec["accepted"][None],
        {k: v[None] for k, v in state.items()},
    )
    return filled, (sides["left"] >= 0) & (sides["right"] >= 0), err


def tally(raw, original, rec, artificial, native, scale, retries):
    filled, dual, err = gaps(raw, rec)
    remain = rec["M_remain"]
    need(
        np.array_equal(raw[~artificial], original[~artificial])
        and np.array_equal(rec["explicit_missing"], native | artificial)
        and not (artificial & native).any()
        and not (artificial & ~remain).any()
        and np.array_equal(filled | remain, native | artificial)
        and not (filled & remain).any()
        and (not artificial.any() or rec["reject"] == 1),
        "Incorrect C14 state or non-target coordinates",
    )
    untouched = observed(original) & ~artificial
    modified = np.linalg.norm(rec["coordinates"] - original, axis=-1) > 1e-6
    evaluable = artificial & filled & (np.isfinite(scale) & (scale > 0))[None, :, None]
    need(
        not evaluable.any() and not (modified & untouched).any(),
        "Unexpected C14 coverage",
    )
    return dict(
        clips=1,
        pad_skipped=int(rec["reject"]),
        retries=retries,
        untouched=int(untouched.sum()),
        modified=int((modified & untouched).sum()),
        native=int(native.sum()),
        native_filled=int((native & filled).sum()),
        native_remaining=int((native & remain).sum()),
        artificial=int(artificial.sum()),
        artificial_filled=int((artificial & filled).sum()),
        artificial_remaining=int((artificial & remain).sum()),
        evaluable=int(evaluable.sum()),
        dual=int(dual.sum()),
        single=int((filled & ~dual).sum()),
        residual_tracks=int(remain.any(0).sum()),
        residual_clips=int(remain.any()),
    ), err


def summary(records, metrics):
    line = dict(condition="C14", draws=len(records))
    for m in metrics:
        seq = [r[m] for r in records if r[m] is not None]
        line[m + "_n"] = len(seq)
        line[m + "_mean"] = mean(seq) if seq else None
        line[m + "_sd"] = stdev(seq) if len(seq) > 1 else None
    return line


def ratio(a, b):
    return a / b if b else None


def tables(totals, channels):
    rounds, groups = [], []
    for d, counts, block in zip(s.DRAWS, totals, channels, strict=True):
        tag = dict(condition="C14", draw=d, seed=s.SCOPE["seeds"][d - 1])
        need(
            counts["clips"] == 1337
            and counts["native_filled"] + counts["native_remaining"] == counts["native"]
            and counts["dual"] + counts["single"] == counts["native_filled"]
            and counts["artificial_filled"] == counts["evaluable"] == 0
            and counts["artificial"] == counts["artificial_remaining"]
            and counts["native_remaining"] + counts["artificial_remaining"]
            == 41 * counts["residual_tracks"],
            "C14 denominators do not close",
        )
        rounds.append(
            dict(
                **tag,
                **counts,
                GFR_pct=ratio(100 * counts["artificial_filled"], counts["artificial"]),
                UMR_pct=ratio(100 * counts["modified"], counts["untouched"]),
                NME_miss=None,
            )
        )
        for name, v in block.items():
            n = v["eligible"]
            need(
                v["changed"] <= v["dependent"] <= v["defined"] and n <= v["dependent"],
                "C14 feature denominators do not close",
            )
            groups.append(
                dict(
                    **tag,
                    group=name,
                    unit="rad" if name == "B_angle" else "px",
                    **v,
                    MAE_before=ratio(v["sum_abs_pre"], n),
                    MAE_after=ratio(v["sum_abs_post"], n),
                    delta_MAE=ratio(v["sum_abs_post"] - v["sum_abs_pre"], n),
                )
            )
    channel_means = []
    for g in feature.GROUPS:
        records = [r for r in groups if r["group"] == g]
        channel_means.append(
            dict(
                group=g,
                unit=records[0]["unit"],
                **summary(records, ("MAE_before", "MAE_after", "delta_MAE")),
            )
        )
    return (
        rounds,
        [summary(rounds, ("GFR_pct", "NME_miss", "UMR_pct"))],
        groups,
        channel_means,
    )


def score(*, authorize_local=False):
    need(authorize_local is True, "Explicit local C14 authorization required")
    keys = s.frozen()
    seal = check_seal()
    need(
        not any((s.OUT / name).exists() for name in (*FILES, "receipt.json")),
        "Existing C14 results",
    )
    cfg = read(s.FROZEN / "protocol.json")
    need(
        cfg["local_evaluation"]["c14"]["groups"] == list(feature.GROUPS),
        "Different C14 feature groups",
    )
    code = s.hashes([Path(__file__), Path(endpoint.__file__), Path(feature.__file__)])
    totals = [Counter() for _ in s.DRAWS]
    channels = [{g: Counter() for g in feature.GROUPS} for _ in s.DRAWS]
    sealed = s.rows(s.WORK / "sealed.csv")
    max_error, absent = 0.0, 0
    for i, row, raw, ball in s.batches(keys):
        outputs = []
        for d, data in zip(s.DRAWS, raw, strict=True):
            digest, state, before, after = s.infer(data, ball)
            need(
                next(sealed, None) == dict(sample=keys[i], draw=str(d), **digest),
                "C14 replay changed",
            )
            outputs.append((state, before, after))
        private = s.WORK / f"private/{i:04d}.npz"
        need(sha(private) == row["private"], "Invalid C14 reference")
        with np.load(private, allow_pickle=False) as upstream:
            xy, manifest_id = upstream["xy"], upstream["manifest"].item()
        obs = observed(xy)
        native = ~obs & obs.any((0, 2))[None, :, None]
        scale, _ = torso_scales(xy, obs, COCO)
        baseline = build_features(xy, ball)
        absent += int((~observed(ball)).sum())
        records = []
        for j, (state, before, after) in enumerate(outputs):
            mask, record = replay_draw(obs, raw[j], keys[i], j + 1, cfg)
            records.append(record)
            counts, err = tally(
                raw[j], xy, state, mask, native, scale, record["retries"]
            )
            max_error = max(max_error, err)
            totals[j].update(counts)
            stats = feature.measure(
                before, after, baseline, state["M_remain"], mask, native, ball=ball
            )
            for name, values in stats.items():
                channels[j][name].update(values)
        need(fingerprint(records) == manifest_id, "C14 draw identity mismatch")
        if (i + 1) % 200 == 0:
            print(now(), "C14 replay", i + 1, flush=True)
    need(
        next(sealed, None) is None and s.frozen() == keys and check_seal() == seal,
        "C14 replay incomplete or dependencies changed",
    )
    verify_files(s.ROOT, code)
    for name, records in zip(FILES, tables(totals, channels), strict=True):
        s.table(s.OUT / name, records)
    save(
        s.OUT / "receipt.json",
        dict(
            **s.SCOPE,
            schema="atsr.ws41.local.c14.score.v1",
            time=now(),
            sources=code,
            files={n: sha(s.OUT / n) for n in (*FILES, "seal.json")},
            ball_dual_zero_frames=absent,
            max_abs_endpoint_replay_px=max_error,
            epsilon=1e-6,
            empty_denominator=None,
            replayed=4011,
            within_draw="pooled",
            across_draws="equal weighting, sample SD",
        ),
    )
    print(now(), "C14 score", sha(s.OUT / "receipt.json"))


def verify():
    """只复核精简交付，完整输入和封存索引保留于本地工作目录。"""
    freeze = s.freeze.check()
    receipt = read(s.OUT / "receipt.json")
    seal = read(s.OUT / "seal.json")
    need(
        freeze["verification"] == s.STAMP
        and all(seal[k] == receipt[k] == v for k, v in s.SCOPE.items())
        and set(receipt["files"]) == {*FILES, "seal.json"}
        and receipt["replayed"] == 4011
        and receipt["max_abs_endpoint_replay_px"] <= 1e-9,
        "C14 receipt mismatch",
    )
    for record in (receipt, seal):
        verify_files(s.ROOT, record["sources"])
    verify_files(s.OUT, receipt["files"])
    rounds = list(s.rows(s.OUT / FILES[0]))
    groups = list(s.rows(s.OUT / FILES[2]))
    need(
        [int(r["draw"]) for r in rounds] == list(s.DRAWS)
        and [int(r["seed"]) for r in rounds] == s.SCOPE["seeds"]
        and all(
            int(r["clips"]) == 1337
            and not int(r["evaluable"])
            and r["NME_miss"] == ""
            and float(r["GFR_pct"]) == 0
            for r in rounds
        )
        and [(int(r["draw"]), r["group"]) for r in groups]
        == [(d, g) for d in s.DRAWS for g in feature.GROUPS],
        "C14 round coverage",
    )
    for r in groups:
        n = int(r["eligible"])
        for field, total in (
            ("MAE_before", "sum_abs_pre"),
            ("MAE_after", "sum_abs_post"),
        ):
            need(
                (not n and not r[field])
                or (n and float(r[field]) == float(r[total]) / n),
                "C14 MAE denominator",
            )
    print("C14 verified", sha(s.OUT / "receipt.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--authorize-local", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.authorize_local:
        score(authorize_local=True)
    verify()
