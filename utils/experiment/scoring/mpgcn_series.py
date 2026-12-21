"""验完 65 份预测和状态再接标签。独立复核不运行模型。"""

from utils.io import need, save, sha
from .. import mpgcn_series as spec
from ..inputs.build import fingerprint
from ..mpgcn_validation import ticket
from ..mpgcn_verify import version
from ..pad_contract import checked_json
from . import mpgcn_validation as validation


def verify_probe_scores(rows, inputs, snapshot):
    """仅用于固定合成探针。由已验参数和公开成员顺序核对八类分量，不调用前向。"""
    boundary = snapshot["parameters"]["boundary"]["values"][0]
    shift = int(snapshot["buffers"]["shift"]["values"][0])
    for ordinal, (row, x) in enumerate(zip(rows, inputs, strict=True)):
        base = x[:8].index(max(x[:8]))
        target = (base + (shift if ordinal >= boundary else 0)) % 8
        for component, actual in enumerate(row["scores"]):
            expected = float(component == target)
            if actual.hex() != expected.hex():
                raise ValueError(
                    f"{row['member']}: component {component} expected {expected}, got {actual}"
                )


def sealed(source, digest):
    head, rounds = spec.manifest(source, digest)
    public = ticket()
    checked = []
    for r in rounds:
        snapshot, record = spec.fetch(source.absolute().parent, head, r)
        try:
            validation.verify_rows(record, record["meta"], public["members"])
            verify_probe_scores(record["rows"], public["inputs"], snapshot)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Epoch {r['epoch']}: {exc}") from exc
        checked.append((r, snapshot, record["rows"]))
    return head, checked


def identity(head, digest):
    return dict(
        schema="atsr.verify.synthetic.counts.v1",
        mode="Verify",
        run=head["run"],
        series_sha256=digest,
        rule="first maximum integer correct",
        version=version(
            "utils/experiment/scoring/mpgcn_validation.py",
            "utils/experiment/inputs/mpgcn_validation.py",
            "utils/experiment/scoring/mpgcn_series.py",
        ),
    )


def score(source, *, series_sha256, binding, out):
    head, checked = sealed(source, series_sha256)
    truth, label_digest = validation.join(binding, checked[0][2])
    summaries = [
        dict(**row, **validation.count(rows, truth, head["sizes"]))
        for row, _, rows in checked
    ]
    ledger = out / "ledger.json"
    save(
        ledger,
        dict(
            **identity(head, series_sha256),
            binding_sha256=label_digest,
            rounds=summaries,
        ),
    )
    return dict(
        ledger=str(ledger),
        ledger_sha256=sha(ledger),
        series_sha256=series_sha256,
        run=head["run"],
        epochs=len(summaries),
    )


def recount(rows, truth, sizes):
    """独立从原始得分取首个最大分量，用整数计数，不依赖初评的预测汇总。"""
    matrix = [[0] * 8 for _ in range(8)]
    hits = []
    for row, y in zip(rows, truth, strict=True):
        p = max(range(8), key=row["scores"].__getitem__)
        matrix[y][p] += 1
        hits.append(int(y == p))
    start = 0
    batches = []
    for length in sizes:
        batches.append(sum(hits[start : start + length]))
        start += length
    correct = sum(matrix[i][i] for i in range(8))
    need(start == len(rows) and sum(batches) == correct, "Count mismatch")
    return dict(
        correct=correct,
        batch_correct=batches,
        matrix=matrix,
        denominator=len(rows),
        sizes=sizes,
    )


def review(source, *, ledger_sha256, series, series_sha256, binding, out=None):
    need(source.name == "ledger.json", "Expected a scored ledger")
    ledger = checked_json(source.absolute(), ledger_sha256)
    need(type(ledger) is dict and type(ledger.get("rounds")) is list, "Invalid ledger")
    claims = ledger.pop("rounds")
    label_digest = ledger.pop("binding_sha256")
    head, checked = sealed(series, series_sha256)
    need(
        fingerprint(ledger) == fingerprint(identity(head, series_sha256)),
        "Wrong ledger source, version or selection rule",
    )
    need(len(claims) == head["epochs"], "Incomplete validation ledger")
    for r, (ref, _, _) in zip(claims, checked, strict=True):
        need(
            type(r) is dict
            and set(r)
            == set(ref) | {"correct", "matrix", "batch_correct", "sizes", "denominator"}
            and type(r["correct"]) is int
            and fingerprint({k: r[k] for k in ref}) == fingerprint(ref),
            f"Epoch {ref['epoch']}: wrong ledger identity",
        )
    truth, actual = validation.join(binding, checked[0][2])
    need(actual == label_digest, "Label binding changed")
    values = []
    for claim, (row, _, rows) in zip(claims, checked, strict=True):
        measured = recount(rows, truth, head["sizes"])
        need(
            fingerprint(claim) == fingerprint(dict(**row, **measured)),
            f"Epoch {row['epoch']}: incorrect ledger fields or counts",
        )
        values.append(measured["correct"])
    best = max(values)
    ties = [i for i, n in enumerate(values, 1) if n == best]
    epoch = ties[0]
    selected, state, _ = checked[epoch - 1]
    spec.restore(state, head, epoch)
    return dict(
        run=head["run"],
        series_sha256=series_sha256,
        rule=ledger["rule"],
        version=ledger["version"],
        ledger_sha256=ledger_sha256,
        correct_by_epoch=values,
        ties=ties,
        epoch=epoch,
        correct=best,
        state_sha256=selected["state"],
        prediction_sha256=selected["prediction"],
        denominator=len(truth),
        entries=len(values) * len(truth),
        strict_reload=True,
        formal_eligible=False,
    )
