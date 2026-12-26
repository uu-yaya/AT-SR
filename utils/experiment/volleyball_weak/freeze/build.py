"""将已经批准的 WS-7 证据制成独立的 v1 快照。禁止覆盖既有冻结。"""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from utils.io import now, verify_files
from utils.experiment.inputs import manifests
from utils.experiment.scoring.rmfm import TOL
from ..roster import ARCHIVE_SHA, MEMBERS_SHA, roster
from ..runner import matrix, perturb, protocol
from . import (
    APPROVED,
    CODE,
    FOLDER,
    READY,
    ROOT,
    ROSTER,
    UPSTREAM,
    WS,
    check,
    digest,
    ensure,
    partition,
    read,
)

BASE = ROOT / WS
RESULTS = BASE / "results"
COMMON = RESULTS / "ws-common20-20261227/calibration.json"


def approved():
    ensure(digest(ROOT / READY) == APPROVED, "unapproved readiness revision")
    report = read(ROOT / READY)
    ensure(report == protocol.verify(), "stale Verify evidence")
    controls = report["controls"].copy()
    ensure(controls.pop("mode") == "Verify", "source stage")
    return report, controls


def evidence(report):
    files = report["sources"].copy()
    for path in (
        ROOT / READY,
        (ROOT / READY).with_name("SHA256SUMS"),
        ROOT / "atsr/point_indices.py",
        ROOT / "utils/experiment/volleyball_weak/archive.py",
        ROOT / "utils/experiment/scoring/rmfm.py",
        ROOT / "utils/experiment/scoring/recognition_59a.py",
        ROOT / "docs/migration/volleyball-sha256.json",
        *(
            ROOT / f"models/mpgcn/{n}/__init__.py"
            for n in ("dataset", "model", "scheduler")
        ),
        *(ROOT / CODE).glob("*.py"),
        BASE / "experiment.yaml",
        BASE / "validation/protocol.yaml",
        RESULTS / "ws-verify-20261226/archive.json",
        RESULTS / "ws-verify-20261226/receipt.json",
        RESULTS / "ws-verify-20261226/WS-41/summary.json",
        RESULTS / "ws-verify-20261226/WS-41/joint_weights.csv",
        RESULTS / "ws-verify-20261226/FS-20.json",
        RESULTS / "ws-scg-20261227/receipt.json",
        RESULTS / "ws-sampling-20261226/receipt.json",
        RESULTS / "ws-recovery-20261227/receipt.json",
    ):
        files[str(path.relative_to(ROOT))] = digest(path)
    for name, section in (
        ("ws-sampling-20261226/receipt.json", "outputs_sha256"),
        ("ws-pad-20261226/receipt.json", "outputs"),
        ("ws-common20-20261227/calibration.json", "outputs"),
        ("ws-pairing-20261227/receipt.json", "files"),
        ("ws-recovery-20261227/receipt.json", "files"),
    ):
        path = RESULTS / name
        item = read(path)
        for key, tag in item[section].items():
            files[str((path.parent / key).relative_to(ROOT))] = tag
        files.update(item.get("sources", {}))
    verify_files(ROOT, files)
    return files


def design(report, cfg, timestamp):
    archive = read(RESULTS / "ws-verify-20261226/archive.json")
    intake = read(RESULTS / "ws-verify-20261226/receipt.json")
    ensure(
        archive["archive_sha256"] == ARCHIVE_SHA
        and archive["members_sha256"] == MEMBERS_SHA
        and archive["crc_and_readback"]
        and intake["source_receipt_sha256"]
        == digest(RESULTS / "ws-verify-20261226/archive.json")
        and intake["split_sizes"] == cfg["clips"],
        "input registration",
    )
    reference = yaml.safe_load(
        (ROOT / "atsr/resources/volleyball/atsr_1.0.0.yaml").read_bytes()
    )
    chosen = yaml.safe_load((BASE / "scg/selection.yaml").read_bytes())
    verify_files(ROOT, chosen["matches_sha256"])
    common = yaml.safe_load((BASE / "common20/protocol.yaml").read_bytes())
    prior = yaml.safe_load((BASE / "validation/protocol.yaml").read_bytes())
    ensure(
        digest(COMMON) == common["calibration_sha256"]
        and common["seeds"] == prior["seeds"] == cfg["seeds"]
        and prior["schema"] == perturb.PROTOCOL
        and prior["domain"] == cfg["split"]
        and prior["numpy"] == common["numpy"]
        and prior["rng"] == common["generator"],
        "random domains",
    )
    with (RESULTS / "ws-pad-20261226/global.csv").open() as stream:
        cutoff = [
            float(r["threshold"])
            for r in csv.DictReader(stream)
            if float(r["alpha"]) == 0.005
        ]
    ensure(
        cutoff == [cfg["detection"]["R"]]
        and chosen["pad"]["threshold"] == cfg["detection"]["W"]
        and chosen["gate"] == reference["gate"]
        and report["ws20_r"] == read(COMMON)["threshold"]
        and read(COMMON)["threshold_v"] == cfg["detection"]["V"],
        "window calibration",
    )
    sampling = read(perturb.POLICY)
    ensure(
        sampling["selected_quantile"] == cfg["quantile"]
        and sampling["target"] == "WS-41",
        "weights",
    )
    conditions = ["C0", *perturb.CONDITIONS]
    ensure(
        len(conditions) == 18
        and set(conditions) == matrix.CONDITIONS | matrix.LOCAL_ONLY,
        "conditions",
    )
    return dict(
        id=report["id"],
        schema="atsr.ws41.protocol.v1",
        status="Frozen",
        frozen_at=timestamp,
        execution_authorized_by_freeze=False,
        split=cfg["split"],
        upstream_commit=read(ROOT / UPSTREAM)["commit"],
        data_archive_sha256=ARCHIVE_SHA,
        archive_members_sha256=MEMBERS_SHA,
        input=dict(
            source="YOLOv8x + BoT-SORT",
            pose_assignment="MP-GCN",
            frames=41,
            coordinates=["x", "y"],
            native_missing="both_xy_zero_in_occupied_slot",
            slots=12,
            joints=17,
            tracks="diagnostic_only",
            ball="unchanged",
            rgb=False,
        ),
        controls=cfg,
        training=report["training_plan"],
        conditions=conditions,
        clean_draw=0,
        perturbed_draws=[1, 2, 3],
        seeds=cfg["seeds"],
        rng=dict(
            derivation=prior["rng"],
            numpy=prior["numpy"],
            protocol=perturb.PROTOCOL,
            data=perturb.DATA,
            split="actual_partition",
            suffix=perturb.SUFFIX,
        ),
        sampling=sampling,
        amplitudes=perturb.FACTORS,
        missing=dict(
            rand_probability=0.1,
            conditions={**perturb.MASKS, "C14": "whole"},
            added="observed_positions_only",
            slot_part_draw="n_of_5n_without_replacement",
            parts=dict(zip(manifests.PART_NAMES, manifests.PART_JOINTS, strict=True)),
            whole_window_max_attempts=perturb.LIMIT,
            redraw_if_emptied_slot=True,
        ),
        offset_draw=dict(
            eligible="observed_centres_excluding_two_frames_each_end_scale_at_least_5px",
            count="(eligible_count + 10) // 20 before mask screening",
            screening=["Rand", "Part-5f"],
            long_screening=["Rand", "Part-10f"],
            same_points_directions=["C3", "C4", "C5", "C6", "C7", *cfg["local_only"]],
            overrides=perturb.SPECIAL,
            shortage="stop",
        ),
        detection=dict(
            cutoffs=cfg["detection"],
            global_targets={"V": 0.005, "R": 0.005, "W": 0.004},
            main="W",
            centres_inclusive=[2, 38],
            comparison="strictly_greater",
        ),
        component_cutoffs=report["component_cutoffs"],
        component_units={
            k: v["unit"]
            for k, v in read(RESULTS / protocol.EVIDENCE["components"])[
                "detectors"
            ].items()
        },
        offset=reference["offset"],
        gate=reference["gate"],
        recovery=reference["missing"],
        gain_reference="G0_accept_all_available_candidates",
        common20=dict(
            **cfg["common20"],
            conditions=conditions[:8],
            assignment_before_slice=True,
            reference="FS-20 HRNet",
            pair_person_by_slot=False,
            source_domains=common["source_domains"],
            rng_protocol=common["schema"],
            calibration_sha256=digest(COMMON),
            thresholds={"V": cfg["detection"]["V"], "R": report["ws20_r"]},
            methods=["Miss-Only", "Naive-Rep", "AT-SR"],
            thresholds_by_source=common["arms"],
            comparison="within_source_paired_changes",
            track_id_groups=["same", "changed", "unclear"],
        ),
        local_evaluation=dict(
            reference="original_observations",
            pad_metrics=["Cov", "Rec", "Prec", "UAR"],
            offset_error="NME_off_all_injected_offsets",
            modification="UMR_all_untouched",
            tolerance_px=TOL,
            native_missing="coverage_only",
            missing_coverage="GFR_all_injected_missing",
            missing_error="NME_miss_common_filled_positive_finite_scale",
            empty_denominator=None,
            pad_rejected="retain_in_evaluation",
            within_draw="pool_counts",
            c14=dict(
                groups=[
                    "J_absolute",
                    "J_relative",
                    "V_1",
                    "V_2",
                    "B_vector",
                    "B_angle",
                    "M_1",
                    "M_2",
                ],
                valid_timesteps=dict(J=41, V=39, B=41, M=39),
                neutral_B_angle="pi/2",
                error="absolute_scalar_error_on_shared_valid_reference_depending_on_unrecovered_artificial_missing",
            ),
        ),
        recognition=cfg["recognition"],
        ablations=matrix.REMOVALS,
        versions=report["versions"],
        comparisons=report["comparisons"],
        metrics=dict(
            MCA="clip_weighted_percent",
            MPCA="equal_weight_8_classes_percent_require_all",
            confusion="true_rows_predicted_columns",
            delta_MCA_pp="B_minus_A",
            transitions=[
                "wrong_to_correct",
                "correct_to_wrong",
                "wrong_to_different_wrong",
            ],
            states=["Clean-Ref", "Unrepaired", "method"],
            omit_states=["C0", "C14"],
            change_tolerance=TOL,
            round_mean="equal",
            sd_ddof=1,
            single_round_sd=None,
            paired_bootstrap=dict(
                unit=cfg["bootstrap_unit"],
                seed=cfg["bootstrap_seed"],
                shared_draws=cfg["paired_rounds"],
                resamples=cfg["bootstrap_draws"],
                statistic="delta_MCA_pp",
                percentiles=[2.5, 97.5],
            ),
        ),
        stages=[
            "train_on_original_and_select_on_validation",
            "seal_test_predictions",
            "score_sealed_predictions",
        ],
    )


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(
            data, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
        stream.write("\n")


def create():
    target = ROOT / FOLDER
    ensure(not target.exists(), "existing v1 freeze")
    report, cfg = approved()
    timestamp = now()
    files = evidence(report)
    spec = design(report, cfg, timestamp)
    split = dict(
        version=cfg["split"],
        state="Frozen",
        unit="video",
        official_test_unchanged=True,
        roster_sha256=files[ROSTER],
        ordered_keys_encoding="video-anchor, UTF-8 LF, no trailing newline",
        parts={k: partition(v) for k, v in roster().items()},
    )
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    with TemporaryDirectory(dir=BASE, prefix=".ws-freeze-") as tmp:
        stage = Path(tmp) / "frozen"
        stage.mkdir()
        for name, data in (("protocol.json", spec), ("split.json", split)):
            write(stage / name, data)
            files[f"{FOLDER}/{name}"] = digest(stage / name)
        cert = dict(
            schema="atsr.ws41.freeze.v1",
            status="verified",
            mode="Verify",
            protocol_frozen=True,
            protocol_id=spec["id"],
            frozen_at=timestamp,
            source_git_head=head,
            source_identity="file_sha256_including_uncommitted_sources",
            readiness_sha256=APPROVED,
            protocol_sha256=digest(stage / "protocol.json"),
            split_sha256=digest(stage / "split.json"),
            sources=files,
            formal=False,
            official_test=False,
            training_started=False,
            labels=False,
            execution_authorized_by_freeze=False,
            verify={
                k: report[k]
                for k in (
                    "paired_inputs",
                    "replayed",
                    "feature_probes",
                    "common20_probes",
                )
            },
            matrix=dict(
                versions=len(spec["versions"]),
                comparisons=len(spec["comparisons"]),
                per_draw_comparisons=sum(
                    1 if c == "C0" else 3 for c, _, _ in spec["comparisons"]
                ),
            ),
        )
        write(stage / "verification.json", cert)
        (stage / "verification.sha256").write_text(
            digest(stage / "verification.json") + "\n"
        )
        result = check(installed=True, bundle=stage)
        ensure(not target.exists(), "existing v1 freeze")
        stage.rename(target)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(create(), indent=2))
