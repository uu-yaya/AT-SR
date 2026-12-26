"""弱监督排球工程核验。只登记 Verify 证据，不签发冻结回执或开启正式阶段。"""

import argparse
import json
from pathlib import Path

from utils.io import need, read, save, sha, verify_files
from ..archive import ROOT, EXPERIMENT
from ..roster import roster
from . import matrix, perturb, repair
from .model_support import CONFIG, sources as model_sources

RESULTS = EXPERIMENT / "results"
BUNDLE = RESULTS / "ws-readiness-20261227"
FROZEN = EXPERIMENT / "frozen/verification.json"
EVIDENCE = {
    "components": "ws-components-20261227/calibration.json",
    "common_cutoff": "ws-common20-20261227/calibration.json",
    "common": "ws-common20-20261227/verification.json",
    "pairing": "ws-pairing-20261227/receipt.json",
    "replay": "ws-replay-20261227/receipt.json",
    "matrix": "ws-matrix-20261227/receipt.json",
}


def dependencies():
    paths = [
        matrix.SPEC,
        CONFIG,
        ROOT / "utils/readers/volleyball_clips.json",
        ROOT / "models/mpgcn/upstream.json",
        ROOT / "atsr/pipeline.py",
        ROOT / "atsr/resources/volleyball/atsr_1.0.0.yaml",
        ROOT / "utils/experiment/sor_evidence.py",
        ROOT / "utils/experiment/predict/pad_components.py",
        ROOT / "utils/experiment/nba/perturb.py",
        EXPERIMENT / "scg/selection.yaml",
        EXPERIMENT / "sampling/selection.yaml",
        EXPERIMENT / "readiness/calibrate.py",
        EXPERIMENT / "readiness/replay.py",
        RESULTS / "ws-pad-20261226/receipt.json",
        RESULTS / "ws-recovery-20261227/seal.json",
        *(RESULTS / name for name in EVIDENCE.values()),
    ]
    for directory in (
        Path(__file__).parent,
        ROOT / "atsr/sor",
        ROOT / "atsr/pad",
        ROOT / "atsr/ofmr",
    ):
        paths.extend(directory.glob("*.py"))
    for name in ("recognition", "recognition_ablation", "recognition_states"):
        paths.append(ROOT / f"utils/experiment/scoring/{name}.py")
    hashes = model_sources()
    hashes.update({str(p.relative_to(ROOT)): sha(p) for p in paths})
    return hashes


def verify():
    """只核对名册、代码、配置和已存摘要，无须读取原始数据和模型。"""
    from .training import preflight

    spec, versions, pairs = matrix.load()
    train = preflight()
    groups = roster()
    need(
        spec["clips"] == {k: len(v) for k, v in groups.items()}
        and spec["training"]
        == dict(
            config=str(CONFIG.relative_to(ROOT)),
            input="original",
            from_scratch=True,
            seed=train["seed"],
            epochs=train["epochs"],
            warm_up=train["cosine"]["warm_up"],
            train_batch_size=train["batch"],
            eval_batch_size=train["batch"],
            selection="most_correct_validation_then_earliest",
            effective_temporal_dilations=train["effective_temporal_dilations"],
        )
        and spec["inputs"] == "JVBM"
        and spec["ball"] == "unchanged"
        and spec["xy_channels"] == 2
        and spec["assignment"] == "original_41"
        and spec["track_ids"] == "diagnostic_only"
        and spec["quantile"] == "P99.9"
        and spec["sampling"]
        == dict(main="ws_p999", C13="position_uniform", **{"WS-FS": "fs_p999"})
        and spec["common20"]
        == dict(
            window=[10, 30],
            pairing=["video", "anchor", "relative_frame"],
            position_uniform=True,
            part_frames=5,
            arms=["FS-20", "WS-20-V", "WS-20-R"],
            recalibration_alpha=0.005,
            recognition=False,
        ),
        "WS-41 design mismatch",
    )
    docs = {}
    hashes = dependencies()
    for k, name in EVIDENCE.items():
        path = RESULTS / name
        rec = read(path)
        verify_files(ROOT, rec.get("sources", {}))
        for section in ("files", "outputs"):
            verify_files(path.parent, rec.get(section, {}))
        need(
            not any(
                rec.get(x)
                for x in (
                    "official_test",
                    "test",
                    "training",
                    "model_training",
                    "labels_used",
                    "labels",
                    "frozen",
                    "formal",
                )
            ),
            f"Outside verification scope: {k}",
        )
        hashes.update(rec.get("sources", {}))
        docs[k] = rec

    comp, common = docs["components"], docs["common_cutoff"]
    need(
        comp["source_receipt"] == sha(RESULTS / "ws-pad-20261226/receipt.json")
        and comp["selection"] == sha(EXPERIMENT / "scg/selection.yaml")
        and comp["script"] == sha(EXPERIMENT / "readiness/calibrate.py")
        and comp["split"] == "train"
        and comp["videos"] == common["videos"] == 31
        and comp["clips"] == common["clips"] == 2720
        and common["frames"] == 20
        and common["alpha"] == 0.005
        and not common["validation_used"]
        and comp["reproduced_alpha_005"],
        "Wrong calibration scope",
    )
    detectors = comp["detectors"]
    need(
        set(detectors) == {"PAD", *spec["components"]}
        and detectors["PAD"]["threshold"] == repair.THRESHOLDS["W"]
        and all(
            (item["included"], item["alpha"], item["alarms"])
            == (16333546, 0.004, 65335)
            for item in detectors.values()
        ),
        "Inconsistent component calibration",
    )
    check = docs["common"]
    idx = docs["matrix"]
    need(
        check["split"] == idx["split"] == "validation"
        and check["calibration_sha256"] == sha(RESULTS / EVIDENCE["common_cutoff"])
        and check["thresholds"]
        == {"V": repair.THRESHOLDS["V"], "R": common["threshold"]}
        and check["versions"] == 352
        and check["sealed_paths"] == 1408
        and check["paired_sources"] == idx["videos"] == 8
        and set(check["samples"]) == set(idx["inputs"]) <= set(groups["validation"])
        and not check["full_validation"]
        and idx["versions"] == len(versions)
        and idx["comparisons"] == len(pairs)
        and idx["features"] == len(versions) * 8
        and idx["per_draw_comparisons"]
        == sum(1 if c == "C0" else 3 for c, _, _ in pairs)
        and idx["ablations"]
        == [[c, m] for m, cs in matrix.REMOVALS.items() for c in cs],
        "Missing common windows or recognition versions",
    )
    pairing, replay = docs["pairing"], docs["replay"]
    need(
        pairing["split"] == replay["split"] == "validation"
        and pairing["seeds"] == spec["seeds"]
        and pairing["protocol"] == perturb.PROTOCOL
        and pairing["domain"] == spec["split"]
        and pairing["clips"] == replay["clips"] == 773
        and pairing["videos"] == 8
        and pairing["versions"] == 773 * (1 + 3 * len(perturb.CONDITIONS))
        and pairing["equal_ws6_versions"] == replay["versions"] == 773 * 25
        and pairing["equal_ws3_offsets"] == 773 * 9
        and replay["component_windows"] == 773 * 13
        and replay["seal"] == sha(RESULTS / "ws-recovery-20261227/seal.json")
        and set(replay["alarm_digests"]) == set(detectors),
        "Incomplete validation replay",
    )
    verify_files(ROOT, hashes)
    return dict(
        schema="atsr.ws41.readiness.v1",
        id=spec["id"],
        mode="Verify",
        protocol_frozen=False,
        training_started=False,
        test=False,
        labels=False,
        sources=hashes,
        training_plan=train,
        controls=spec,
        comparisons=list(map(list, pairs)),
        versions=list(map(list, versions)),
        paired_inputs=pairing["versions"],
        replayed=replay["versions"],
        feature_probes=idx["features"],
        common20_probes=check["versions"],
        ws20_r=common["threshold"],
        component_cutoffs={k: v["threshold"] for k, v in detectors.items()},
    )


def require_frozen(verification, stage):
    """正式阶段只能接受另行批准、明确绑定本次完整核验结果的冻结回执。"""
    need(stage in ("train", "predict", "score"), "Unknown WS-41 stage")
    path = Path(verification)
    need(
        path.resolve() == FROZEN and path.is_file() and not path.is_symlink(),
        "WS-41 requires a separate frozen/verification.json",
    )
    need(
        sha(path) == FROZEN.with_suffix(".sha256").read_text().strip(),
        "Freeze digest mismatch",
    )
    cert = read(path)
    report = BUNDLE / "receipt.json"
    need(
        cert["schema"] == "atsr.ws41.freeze.v1"
        and cert["protocol_frozen"] is True
        and cert["status"] == "verified"
        and cert["readiness_sha256"] == sha(report)
        and cert["protocol_id"] == matrix.load()[0]["id"]
        and read(report) == verify(),
        "Stale or incomplete WS-41 freeze",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="首次写入核验回执")
    args = parser.parse_args()
    result = verify()
    path = BUNDLE / "receipt.json"
    if args.record:
        BUNDLE.mkdir(exist_ok=False)
        save(path, result)
        (BUNDLE / "SHA256SUMS").write_text(f"{sha(path)}  receipt.json\n")
    need(
        read(path) == result
        and (BUNDLE / "SHA256SUMS").read_text().split() == [sha(path), "receipt.json"],
        "Verify receipt differs",
    )
    print(
        json.dumps(
            dict(
                mode=result["mode"],
                sha256=sha(path),
                sources=len(result["sources"]),
                versions=len(result["versions"]),
                pairs=len(result["comparisons"]),
                frozen=False,
                training=False,
                test=False,
            )
        )
    )


if __name__ == "__main__":
    main()
