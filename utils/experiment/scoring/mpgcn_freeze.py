"""V13。仅演练合成模型交付，评分端复核原始登记、完整账本和独立回执。"""

from pathlib import Path
from tempfile import TemporaryDirectory

from utils.io import need, save, sha
from .. import mpgcn_series as spec
from ..inputs.build import fingerprint
from ..mpgcn_verify import version
from ..pad_contract import checked_bytes, checked_json, key
from ..predict import mpgcn_frozen as public
from . import mpgcn_series as scoring


def witness(source, digest, series_sha256, ledger_sha256):
    doc = checked_json(source.absolute(), key(digest))
    need(
        type(doc) is dict
        and doc.get("schema") == "atsr.mpgcn.verify.v1"
        and doc.get("entry") == "--review-mpgcn"
        and doc.get("scope") == "synthetic"
        and doc.get("ok") is True
        and doc.get("mode") == "Verify"
        and doc.get("formal") is False
        and doc.get("formal_eligible") is False
        and doc.get("strict_reload") is True
        and doc.get("series_sha256") == key(series_sha256)
        and doc.get("ledger_sha256") == key(ledger_sha256),
        "Expected the original synthetic review for this series and ledger",
    )
    for k in (
        "schema",
        "entry",
        "scope",
        "command",
        "environment",
        "time",
        "ok",
        "mode",
        "formal",
    ):
        doc.pop(k)
    return doc


def publish(out, header, chosen, evidence_id, raw):
    info = public.identity(header, chosen["epoch"], chosen["state"], evidence_id)
    target = out / "inference"
    need(not target.exists(), "Preserve previous handoff")
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        model = stage / "model.json"
        identity = stage / "identity.json"
        model.write_bytes(raw)
        save(identity, info)
        pin = sha(identity)
        model.chmod(0o444)
        identity.chmod(0o444)
        public.load(identity, pin, purpose="Verify")
        stage.rename(target)
    return dict(
        identity=str(target / "identity.json"),
        identity_sha256=pin,
        approval=info["approval"],
        evidence_id=evidence_id,
        model_sha256=chosen["state"],
    )


def freeze(
    source, *, review_sha256, ledger, ledger_sha256, series, series_sha256, binding, out
):
    out.chmod(0o700)
    original = witness(source, review_sha256, series_sha256, ledger_sha256)
    head, rounds = spec.manifest(series, series_sha256)
    need(
        head["schema"] == "atsr.verify.synthetic.series.v2",
        "This registration has no original graph and feature contract",
    )
    need(original["run"] == head["run"], "Foreign review")
    # 对全部逐轮封存先验封再关联标签，从原始分量重算判对数，不做前向。
    measured = scoring.review(
        ledger,
        ledger_sha256=ledger_sha256,
        series=series,
        series_sha256=series_sha256,
        binding=binding,
    )
    need(fingerprint(measured) == fingerprint(original), "Independent review differs")
    values = measured["correct_by_epoch"]
    epoch = values.index(max(values)) + 1
    chosen = rounds[epoch - 1]
    need(
        type(measured["epoch"]) is int
        and measured["epoch"] == epoch
        and measured["prediction_sha256"] == chosen["prediction"]
        and measured["state_sha256"] == chosen["state"],
        "Not the first peak of the registered run",
    )
    # 只复制原始字节。登记不允许外部指定检查点或按文件名搜索。
    model = series.absolute().parent / f"state-{epoch:02d}.json"
    raw = checked_bytes(model, chosen["state"])
    evidence = dict(
        run=head["run"],
        epoch=epoch,
        review_sha256=review_sha256,
        ledger_sha256=ledger_sha256,
        series_sha256=series_sha256,
        prediction_sha256=chosen["prediction"],
        formal_eligible=False,
        version=version(
            "utils/experiment/scoring/mpgcn_freeze.py",
            "utils/experiment/predict/mpgcn_frozen.py",
        ),
    )
    package = publish(out, head, chosen, fingerprint(evidence), raw)
    return dict(
        **evidence,
        **package,
        verified_epochs=len(values),
        verified_entries=measured["entries"],
    )
