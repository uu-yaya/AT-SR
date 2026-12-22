"""V03。受控端验证登记与独立摘要，推理侧只接收 P5 已冻结的两个文件。"""

from pathlib import Path

from utils.io import need
from .. import mpgcn_series
from ..inputs.build import fingerprint
from ..inputs.recognition_lineage import lineage as expected_lineage
from ..mpgcn_verify import version
from ..pad_contract import checked_json, key
from ..predict.mpgcn_frozen import receive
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
    net, info = receive(path, identity_sha256, purpose="Verify")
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
        version=version("utils/experiment/scoring/recognition_admission.py"),
    )
