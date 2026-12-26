"""汇总 NBA 训练集标定和验证集核验。将识别矩阵、实现和依赖一并绑定。"""

from utils.io import need, now, read, save, sha, verify_files
from . import calibration, freeze, matrix, perturb, recognition, training
from .verify_c14 import rows

ROOT = training.ROOT


def identity():
    paths = [
        matrix.SPEC,
        training.CONFIG,
        ROOT / freeze.PROTOCOL,
        ROOT / freeze.SPLIT,
        ROOT / freeze.UPSTREAM,
        ROOT / "uv.lock",
        ROOT / "atsr/__init__.py",
        ROOT / "atsr/access.py",
        ROOT / "atsr/observations.py",
        ROOT / "atsr/pipeline.py",
        ROOT / "atsr/point_indices.py",
        ROOT / "utils/io.py",
        ROOT / "utils/experiment/sor_evidence.py",
        ROOT / "utils/experiment/predict/pad_components.py",
        ROOT / "utils/experiment/scoring/recognition_ablation.py",
        ROOT / "utils/experiment/scoring/rmfm.py",
        ROOT / "utils/readers/anatomy.py",
        ROOT / "atsr/resources/volleyball/atsr_1.0.0.yaml",
        ROOT / "models/mpgcn/reader/nba_reader.py",
        ROOT / "models/mpgcn/reader/pose_reassign.py",
        ROOT / "models/mpgcn/scheduler/__init__.py",
        ROOT / "models/mpgcn/model/__init__.py",
        ROOT / "utils/readers/registry.py",
        ROOT / "models/mpgcn/dataset/utils.py",
        ROOT / "models/mpgcn/dataset/graphs.py",
    ]
    for path in (
        "utils/experiment/nba",
        "utils/experiment/inputs",
        "atsr/pad",
        "atsr/sor",
        "atsr/ofmr",
        "models/mpgcn/dataset/atsr_feeders",
    ):
        paths.extend((ROOT / path).glob("*.py"))
    return training._sources() | {str(p.relative_to(ROOT)): sha(p) for p in paths}


def _checked(folder, files):
    rec = read(folder / "receipt.json")
    need(
        rec["status"] == "verified" and set(rec["files"]) == set(files),
        "Missing verification artifacts",
    )
    verify_files(folder, rec["files"])
    return rec


def _protocol(folder, seeds):
    protocol = read(folder / "protocol.json")
    need(
        protocol["split"] == "validation"
        and not protocol["activity_labels"]
        and not protocol["official_test"]
        and protocol["seeds"] == seeds,
        "Invalid validation source",
    )
    return protocol


def _paired(folder, seeds, keys):
    rec = _checked(
        folder, ("protocol.json", "pairs.csv", "observable.csv", "private.csv")
    )
    protocol = _protocol(folder, seeds)
    verify_files(ROOT, protocol["code"])
    verify_files(ROOT, protocol["sources"])
    manifests = rows(folder / "private.csv")
    need(
        [r["sample_id"] for r in manifests] == list(keys)
        and not protocol["model_training"],
        "Unmatched NBA private inputs",
    )
    for i, r in enumerate(manifests):
        need(
            i == int(r["index"])
            and sha(folder / "private" / f"{i:04}.npz") == r["sha256"],
            "Changed NBA input selection",
        )
    expected = {("C0", 0)} | {(c, d) for c in perturb.CONDITIONS for d in range(1, 4)}
    observed = rows(folder / "observable.csv")
    need(
        len(observed) == rec["total"] == len(keys) * len(expected)
        and {(r["sample_id"], r["condition"], int(r["draw"])) for r in observed}
        == {(k, c, d) for k in keys for c, d in expected}
        and rec["unchanged_xy"] == len(keys) * 22
        and rec["added"] == len(keys) * 27,
        "Unpaired NBA versions",
    )
    series = rows(folder / "pairs.csv")
    expected_draws = [(k, d, seed) for k in keys for d, seed in enumerate(seeds, 1)]
    need(
        [(r["sample_id"], int(r["draw"]), int(r["seed"])) for r in series]
        == expected_draws
        and all(
            r["weighted_pool_sha256"]
            == r["uniform_pool_sha256"]
            == r["transfer_pool_sha256"]
            and all(r[arm + "_actual"] == r["planned"] for arm in perturb.WEIGHTS)
            for r in series
        ),
        "Mismatch in paired draws, populations or counts",
    )
    totals = rec["totals"]
    for name in ("observed", "part", "long", "rand", "planned"):
        need(
            sum(int(r[name]) for r in series)
            == totals["long_missing" if name == "long" else name],
            "Mismatch in NBA perturbation totals",
        )
    return rec


def _calibrated(folder, spec):
    rec = read(folder / "receipt.json")
    params = calibration.read_parameters(folder)
    need(
        rec["code_sha256"] == sha(calibration.__file__)
        and rec["split"] == "train"
        and not rec["test_used"]
        and not rec["validation_inputs_used"]
        and params["target_g"] == spec["detection"]["N"]
        and params["primary_alpha"] == spec["target_alpha"]
        and {r["removed"]: r["prior_threshold"] for r in rec["rows"]}["PAD"]
        == spec["detection"]["R"]
        and (rec["clips"], rec["games"]) == (6096, 121),
        "Stale NBA threshold receipt",
    )
    decision = read(calibration.DECISION)
    need(
        sha(calibration.DECISION) == calibration.G19_SEAL
        and {r["removed"] for r in rec["rows"]}
        == {"PAD", "MedSub", "ScaleNorm", "PeakFilter"}
        and all(
            r["included"] == decision["training"]["included"]
            and r["alpha"] == spec["target_alpha"]
            for r in rec["rows"]
        ),
        "NBA detector coverage changed",
    )
    return params


def verify(evidence, output):
    sources = identity()
    spec, plan, pairs = matrix.load()
    training_plan = training.preflight()
    frozen = read(ROOT / freeze.PROTOCOL)
    need(
        frozen["status"] == spec["mode"] == "Frozen"
        and frozen["id"] == spec["protocol"]
        and frozen["training"] == training_plan
        and frozen["split"] == spec["split"]
        and sha(ROOT / freeze.SPLIT) == training.SPLIT_ID
        and frozen["sampling"]["nba"] == list(perturb.NBA)
        and frozen["sampling"]["volleyball"] == list(perturb.VOLLEYBALL)
        and frozen["recognition"] == spec["recognition"]
        and frozen["comparisons"] == [list(pair) for pair in pairs]
        and frozen["seeds"] == spec["seeds"]
        and frozen["detection"] == spec["detection"]
        and frozen["amplitudes"] == perturb.FACTORS
        and frozen["mask_types"] == perturb.MASKS,
        "Frozen NBA policy and implementation differ",
    )
    keys = training.roster("validation")
    recognition._comparison_indices(recognition._plan(plan), pairs)
    n = len(keys)
    params = _calibrated(evidence / "calibration", spec)
    need(frozen["calibration"] == params, "Calibration changed after freeze")
    inputs = _paired(evidence / "paired", spec["seeds"], keys)
    replay = evidence / "replay-final"
    old = read(replay / "receipt.json")
    verify_files(ROOT, old["sources"])
    need(
        old["status"] == "verified"
        and old["split"] == "validation"
        and not old["activity_labels"]
        and not old["training"]
        and not old["test"]
        and old["windows"] == n * 22
        and old["components"] == n * 13
        and old["sha256"] == sha(replay / "replay.csv")
        and sha(evidence / "calibration/receipt.json") in old["sources"].values(),
        "Incomplete NBA replay",
    )
    c14 = evidence / "c14-final"
    whole = _checked(
        c14, ("windows.csv", "components.npy", "protocol.json", "attempts.jsonl")
    )
    protocol = _protocol(c14, spec["seeds"])
    verify_files(ROOT, protocol["source_sha256"])
    records = rows(c14 / "windows.csv")
    need(
        not protocol["training"]
        and not protocol["formal"]
        and protocol["threshold"] == params["target_g"]
        and whole["windows"] == 3 * n
        and [(r["sample_id"], int(r["draw"])) for r in records]
        == [(k, d) for k in keys for d in (1, 2, 3)],
        "Incomplete C14 coverage",
    )
    smoke = _checked(evidence / "matrix", ("inputs.json",))
    verify_files(ROOT, smoke["sources"])
    need(
        smoke["c14"] == sha(c14 / "receipt.json")
        and smoke["games"] == 30
        and smoke["versions"] == len(plan)
        and smoke["pairs"] == len(pairs)
        and smoke["features"] == 30 * len(plan)
        and smoke["split"] == "validation"
        and not any(smoke[k] for k in ("test", "training", "labels")),
        "Incomplete NBA matrix",
    )
    need(sources == identity(), "Implementation changed during audit")
    raw = inputs["totals"]
    need(
        raw["observed"] == whole["totals"]["observed"],
        "Different eligible input populations",
    )
    numeric = read(evidence / "calibration/receipt.json")["rows"]
    flags = recognition._comparison_rows(recognition._comparison_indices(plan, pairs))
    receipts = {
        name: sha(evidence / name / "receipt.json")
        for name in ("calibration", "paired", "c14-final", "replay-final", "matrix")
    }
    output.mkdir(parents=True, exist_ok=False)
    save(
        output / "receipt.json",
        dict(
            schema="nba.verify.v1",
            mode="Verify",
            status="verified",
            time=now(),
            training=training_plan,
            calibration=params,
            included=numeric[0]["included"],
            train_alarms={r["removed"]: r["alarms"] for r in numeric},
            missing=dict(
                observed=raw["observed"],
                part_5f=raw["part"],
                part_18f=raw["long_missing"],
            ),
            offsets={arm: raw[arm]["actual"] for arm in perturb.WEIGHTS},
            sources=sources,
            receipts=receipts,
            formal=False,
            protocol_frozen=True,
            training_started=False,
            official_test=False,
            labels=False,
            inputs=dict(
                unchanged=old["windows"],
                new=inputs["added"],
                C14=whole["windows"],
                total=inputs["total"] + whole["windows"],
                pad_components=old["components"],
            ),
            c14=whole["totals"],
            matrix=dict(
                versions=len(plan),
                comparisons=len(pairs),
                comparisons_by_round=len(flags),
                validation_features=smoke["features"],
                validation_games=smoke["games"],
            ),
        ),
    )
    return output / "receipt.json"


def require_verified(path):
    canonical = freeze.check(installed=True)["verification"]
    need(sha(path) == canonical, "Expected the frozen NBA verification record")
    rec = read(path)
    need(
        rec["schema"] == "nba.verify.v1"
        and rec["status"] == "verified"
        and rec["mode"] == "Verify"
        and not any(
            rec[k] for k in ("formal", "training_started", "official_test", "labels")
        )
        and rec["sources"] == identity()
        and rec["training"] == training.preflight()
        and set(rec["receipts"])
        == {"calibration", "paired", "c14-final", "replay-final", "matrix"},
        "Missing or stale NBA Verify receipt",
    )
    return sha(path)
