"""用既有 WS-6 封存结果核对 WS-41 主方案和检测消融，仅回放验证集。"""

import argparse
from hashlib import sha256

import numpy as np
from mpgcn.dataset.atsr_feeders.volleyball_weak import build_features, apply_rmfm
from utils.experiment.volleyball_weak.runner import repair
from utils.experiment.volleyball_weak.archive import EXPERIMENT, ROOT
from utils.io import bits, sha, need, save, read, verify_files, now
from ws_inputs import batches, WORK, OUT, VERSIONS
from ws_trace import rows

TARGET = EXPERIMENT / "results/ws-replay-20261227"
CALIBRATION = EXPERIMENT / "results/ws-components-20261227/calibration.json"


def check():
    seal = read(OUT / "seal.json")
    verify_files(ROOT, seal["sources"])
    index = WORK / "sealed.csv"
    need(
        sha(index) == seal["index"]
        and sha(OUT / "inputs.json") == seal["inputs"]
        and not any(seal[k] for k in ("training", "labels", "test")),
        "Invalid WS-6 input seal",
    )
    detectors = read(CALIBRATION)["detectors"]
    need(detectors["PAD"]["threshold"] == repair.THRESHOLDS["W"], "Main cutoff changed")
    checked, skipped, variants = 0, 0, 0
    fingerprint = {k: sha256() for k in detectors}
    sources = {
        str(p.relative_to(ROOT)): sha(p)
        for p in (
            CALIBRATION,
            ROOT / "utils/experiment/volleyball_weak/runner/repair.py",
            EXPERIMENT / "readiness/replay.py",
        )
    }
    for (i, raw, ball, flags, corrected, _), entry in zip(
        batches(), rows(index), strict=True
    ):
        need(
            i == int(entry["index"])
            and bits(raw) == entry["input_xy"]
            and bits(ball) == entry["ball"],
            "Window or ball mismatch",
        )
        states = []
        digest = sha256()
        for j, (condition, draw) in enumerate(VERSIONS):
            s = repair.repair(raw[j])
            need(
                np.array_equal(s["accepted"], flags[j])
                and np.array_equal(s["after_offsets"], corrected[j]),
                f"WS-5 mismatch {i}/{j}",
            )
            states.append(s)
            before = build_features(s["coordinates"], ball)
            after = apply_rmfm(before.copy(), s["M_remain"])
            for tensor in (before, after):
                digest.update(np.ascontiguousarray(tensor).view("u1"))
            if condition in (0, 3, 4, 5, 6):
                can, alarms = repair.detection_ablation(raw[j], detectors)
                need(np.array_equal(alarms["PAD"], s["alarm"][2:-2]), "PAD mismatch")
                for name, mask in alarms.items():
                    fingerprint[name].update(np.packbits(mask).tobytes())
                variants += 1
            skipped += s["reject"]
            checked += 1
        need(digest.hexdigest() == entry["features"], f"JVBM mismatch {i}")
        for old, key in (
            ("coordinates", "coordinates"),
            ("post_valid", "post_valid"),
            ("remaining", "M_remain"),
            ("explicit_missing", "explicit_missing"),
        ):
            need(bits(np.stack([s[key] for s in states])) == entry[old], f"{i} {old}")
        written = np.stack([s["explicit_missing"] & s["post_valid"] for s in states])
        need(bits(written) == entry["written"], "Imputation mismatch")
        if (i + 1) % 100 == 0:
            print(now(), i + 1, checked, flush=True)
    need(
        checked == seal["versions"] == 773 * 25
        and variants == 773 * 13
        and skipped == 2626,
        "Incomplete WS-6 replay",
    )
    verify_files(ROOT, sources)
    return dict(
        split="validation",
        clips=773,
        versions=checked,
        pad_skipped=skipped,
        component_windows=variants,
        seal=sha(OUT / "seal.json"),
        sources=sources,
        labels=False,
        training=False,
        test=False,
        checked=[
            "accepted",
            "after_offsets",
            "coordinates",
            "post_valid",
            "remaining",
            "explicit_missing",
            "written",
            "JVBM before and after RMFM",
        ],
        alarm_digests={k: v.hexdigest() for k, v in fingerprint.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    result = check()
    if args.verify:
        need(read(TARGET / "receipt.json") == result, "Changed replay")
    else:
        TARGET.mkdir(exist_ok=False)
        save(TARGET / "receipt.json", result)
    print(result)
