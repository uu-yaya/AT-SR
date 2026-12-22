"""V03。受控端验证登记与独立摘要，推理侧只接收 P5 已冻结的两个文件。"""

from datetime import datetime, timedelta
from pathlib import Path

from utils.io import need
from .. import mpgcn_series
from ..inputs.build import fingerprint
from ..inputs.recognition_lineage import lineage as expected_lineage
from ..mpgcn_verify import version
from ..pad_contract import checked_json, key
from ..predict.recognition_model import open_probe
from . import mpgcn_freeze, mpgcn_series as scoring


def verify_fields(actual, expected, location):
    need(isinstance(actual, dict), f"Missing {location}")
    for field, value in expected.items():
        if field not in actual or fingerprint(actual[field]) != fingerprint(value):
            if isinstance(value, list) and isinstance(actual.get(field), list):
                for i, (a, b) in enumerate(zip(actual[field], value)):
                    need(
                        fingerprint(a) == fingerprint(b),
                        f"{location}.{field}[{i}] differs",
                    )
            raise ValueError(f"{location}.{field} missing or different")


def registration(doc, source, series, review, ledger, binding):
    fields = """approval command entry environment epoch evidence_id formal formal_eligible
        identity identity_sha256 ledger_sha256 mode model_sha256 ok prediction_sha256
        review_sha256 run schema scope series_sha256 time verified_entries verified_epochs version"""
    need(set(doc) == set(fields.split()), "Unexpected freeze receipt fields")
    env = doc["environment"]
    need(
        type(env) is dict
        and set(env) == {"numpy", "platform", "python", "torch"}
        and all(isinstance(v, str) and v.strip() for v in env.values()),
        "Invalid freeze environment",
    )
    need(
        isinstance(doc["time"], str)
        and datetime.fromisoformat(doc["time"]).utcoffset() == timedelta(hours=8),
        "Invalid freeze time",
    )
    args = doc["command"]
    need(
        type(args) is list and all(type(v) is str and v for v in args),
        "Invalid freeze command",
    )
    flags: dict[str, str] = {}
    it = iter(args)
    for arg in it:
        k, sep, val = arg.partition("=")
        if not sep:
            val = next(it, "")
        need(k not in flags and val, "Duplicate or missing freeze option")
        flags[k] = val
    paths = {
        "--freeze-mpgcn": review,
        "--ledger": ledger,
        "--series": series,
        "--binding": binding,
    }
    pins = {
        "--" + k + "-sha256": doc[k + "_sha256"] for k in ("review", "ledger", "series")
    }
    need(
        set(flags) == set(paths) | set(pins) | {"--output-root"}
        and all(Path(flags[k]).absolute() == v.absolute() for k, v in paths.items())
        and all(flags[k] == v for k, v in pins.items())
        and Path(flags["--output-root"]).resolve() / "mpgcn" / "Verify"
        == source.absolute().parent.parent,
        "Foreign freeze command or dependencies",
    )


def admit(
    source,
    *,
    freeze_sha256,
    identity_sha256,
    series,
    ledger,
    binding,
    review,
    lineage,
    lineage_sha256,
    require_formal=False,
    out=None,
):
    need(not require_formal, "No Formal P5 registration. No fallback or training")
    frozen = checked_json(source.absolute(), key(freeze_sha256))
    verify_fields(
        frozen,
        dict(
            schema="atsr.mpgcn.verify.v1",
            entry="--freeze-mpgcn",
            mode="Verify",
            scope="synthetic",
            formal=False,
            formal_eligible=False,
            ok=True,
        ),
        "freeze",
    )
    need(
        frozen["identity_sha256"] == key(identity_sha256),
        "Controlled identity pin differs",
    )
    registration(frozen, source, series, review, ledger, binding)
    series_id = key(frozen["series_sha256"])
    ledger_id = key(frozen["ledger_sha256"])
    expected = expected_lineage(series, series_id)
    actual = checked_json(lineage.absolute(), key(lineage_sha256))
    verify_fields(actual, expected, "lineage")
    need(set(actual) == set(expected), "Unexpected lineage fields")
    head, rounds = mpgcn_series.manifest(series, series_id)
    verify_fields(
        frozen,
        dict(
            run=head["run"],
            version=version(
                "utils/experiment/scoring/mpgcn_freeze.py",
                "utils/experiment/predict/mpgcn_frozen.py",
            ),
        ),
        "freeze",
    )
    original = mpgcn_freeze.witness(
        review, frozen["review_sha256"], series_id, ledger_id
    )
    # P5 先按固定公开探针核对全部 65 × 773 条封存，再关联合成绑定和逐轮整数。
    measured = scoring.review(
        ledger,
        ledger_sha256=ledger_id,
        series=series,
        series_sha256=series_id,
        binding=binding,
    )
    need(
        fingerprint(original) == fingerprint(measured), "P5 review differs from replay"
    )
    counts = measured["correct_by_epoch"]
    epoch = counts.index(max(counts)) + 1
    row = rounds[epoch - 1]
    evidence = dict(
        run=head["run"],
        epoch=epoch,
        review_sha256=frozen["review_sha256"],
        ledger_sha256=ledger_id,
        series_sha256=series_id,
        prediction_sha256=row["prediction"],
        formal_eligible=False,
        version=frozen["version"],
    )
    verify_fields(
        frozen,
        dict(
            **evidence,
            evidence_id=fingerprint(evidence),
            model_sha256=row["state"],
            verified_epochs=len(rounds),
            verified_entries=measured["entries"],
        ),
        "selection",
    )
    # 摘要取自初次留存的受控回执，不对待验副本重签。
    path = Path(frozen["identity"])
    need(
        path == source.absolute().parent / "inference" / "identity.json",
        "Foreign handoff location",
    )
    net, info = open_probe(path, identity_sha256)
    verify_fields(
        info,
        dict(
            run=head["run"],
            epoch=epoch,
            header_id=fingerprint(head),
            model_sha256=row["state"],
            contract=head["contract"],
            approval=frozen["approval"],
            evidence_id=frozen["evidence_id"],
        ),
        "inference identity",
    )
    need(
        not net.training and not any(p.requires_grad for p in net.parameters()),
        "Not read-only",
    )
    return dict(
        run=head["run"],
        epoch=epoch,
        ties=measured["ties"],
        correct_by_epoch=counts,
        checked_entries=measured["entries"],
        training_executed=False,
        formal_eligible=False,
        rosters={
            s: dict(
                videos=len({r["video"] for r in expected[s]}),
                members=len(expected[s]),
                digest=fingerprint(expected[s]),
            )
            for s in ("train", "validation")
        },
        contract=head["contract"],
        lineage_sha256=lineage_sha256,
        freeze_sha256=freeze_sha256,
        identity_sha256=identity_sha256,
        model_sha256=row["state"],
        approval=info["approval"],
        use="Verify P5 synthetic 10-component Probe identity only",
        version=version(
            "utils/experiment/scoring/recognition_admission.py",
            "utils/experiment/predict/recognition_model.py",
        ),
    )
