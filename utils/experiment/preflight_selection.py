"""F09。仅用 F02 合成视图与 F08 符号状态，分开封存、评分和下游只读交接。"""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import re

from . import preflight_sources as sources
from .preflight import digest
from .preflight_source_volleyball import NAME, fingerprint, ordered_members
from .preflight_train_events import verify_for_selection

# F02 validate/validation 固定投影，按全部获准字段重算每个有序成员。
_INPUTS = "b59a623db99443a27d7aad6fad35cdf7809aae0c1fc4b65901d07cb39e69f822"
_TICKET = "b7a59be9d1fb08cf51fc2c90bfa0e8e2b67f190ac99dabba29bda838de8490a5"
_EPOCHS, _N, _SIZE = 65, 773, 16
_FIELDS = ("epoch", "steps", "model", "buffers", "state_sha256")


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _meta(kind, run_id):
    return dict(
        schema=f"atsr.preflight.synthetic.{kind}.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        execution=False,
        run_id=run_id,
        implementation=sha256(Path(__file__).read_bytes()).hexdigest(),
        backend="validation-score-stub",
    )


def _ticket():
    return dict(
        adapter=NAME,
        mode="synthetic-Verify",
        formal_eligible=False,
        role="validate",
        split="validation",
        binding=_TICKET,
    )


class ValidationStub:
    """固定算术替身，只接收符号模型和无标签的有序输入摘要。"""

    __slots__ = ()

    def batch(self, state, start, members, observations):
        # 八轮重复同一类序构造并列。全部原始分量还绑定本轮参数、缓冲和输入。
        shift = int(state["model"][:8], 16) ^ int(state["buffers"][:8], 16)
        rows = []
        for i, (member, token) in enumerate(
            zip(members, observations, strict=True), start
        ):
            top = (i + state["epoch"] - 1) % 8
            salt = (shift ^ int(token[:8], 16)) % 997
            scores = [float((8 - (c - top) % 8) * 1000 + salt) for c in range(8)]
            rows.append(dict(member=member, scores=scores))
        return rows


def _predict(stub, state, members, observations):
    rows, batches = [], []
    for i in range(0, _N, _SIZE):
        batch = stub.batch(
            state, i, members[i : i + _SIZE], observations[i : i + _SIZE]
        )
        batches.append(dict(start=i, size=len(batch), sha256=digest(batch)))
        rows.extend(batch)
    _require(
        [b["size"] for b in batches] == [16] * 48 + [5], "Wrong validation batches"
    )
    return rows, batches


def _entry(state, batches, seal, pin):
    return dict(state=state, batches=batches, seal=seal, seal_sha256=pin)


def seal_validation(view, training, training_pin, *, run_id, stub):
    """预测侧只接收验证观测与合成训练凭据。全部封存结束后才可进入 select。"""
    _require(
        type(stub) is ValidationStub, "Only the isolated validation stub is allowed"
    )
    states = verify_for_selection(training, training_pin, run_id=run_id)
    ticket = sources.verify_view(view, "validate", "validation")
    _require(ticket == _ticket(), "Wrong validation role or binding")
    members = [r["member"] for r in view["rows"]]
    inputs = [
        digest({k: fingerprint(v) for k, v in row.items()}) for row in view["rows"]
    ]
    _require(digest(inputs) == _INPUTS, "Validation observations changed")
    epochs = []
    for state in states:
        rows, batches = _predict(stub, state, members, inputs)
        seal, pin = sources.seal_scores(view, rows)
        epochs.append(_entry(state, batches, seal, pin))
    series = dict(
        **_meta("validation", run_id),
        training_sha256=training_pin,
        observations=inputs,
        epochs=epochs,
    )
    return series, digest(series)


def _checked(series, pin, training, training_pin, run_id):
    _require(
        type(series) is dict and type(pin) is str and digest(series) == pin,
        "Bad external validation pin",
    )
    inputs, rows = series.get("observations"), series.get("epochs")
    header = {k: v for k, v in series.items() if k not in {"observations", "epochs"}}
    _require(
        digest(header)
        == digest(dict(**_meta("validation", run_id), training_sha256=training_pin)),
        "Validation run, fields, version or purpose mismatch",
    )
    _require(
        type(inputs) is list and digest(inputs) == _INPUTS,
        "Changed observation order or input",
    )
    _require(
        type(rows) is list and len(rows) == _EPOCHS, "Expected 65 validation seals"
    )
    states = verify_for_selection(training, training_pin, run_id=run_id)
    members = ordered_members("validation")
    # 即使外层摘要被重算，也须先复核每个状态、成员、得分分量与批界。此处没有标签。
    for state, row in zip(states, rows, strict=True):
        expected, batches = _predict(ValidationStub(), state, members, inputs)
        seal = dict(**_ticket(), predictions=expected)
        reference = _entry(state, batches, seal, digest(seal))
        _require(
            type(row) is dict and row == reference and digest(row) == digest(reference),
            f"Epoch {state['epoch']}: invalid validation seal, scores, batches or state",
        )
    return states


def _count(scored):
    # 并列最高分取类别顺序首项。尾批只计五件，按片段累加整数判对数。
    rows = scored["rows"]
    hits = [
        max(range(8), key=row["scores"].__getitem__) == row["label"] for row in rows
    ]
    counts = [sum(hits[i : i + _SIZE]) for i in range(0, len(rows), _SIZE)]
    return dict(
        correct=sum(counts), batch_correct=counts, seal_sha256=scored["seal_sha256"]
    )


def _reload(training, pin, state, row, inputs):
    _require(digest(training) == pin, "Training receipt changed during selection")
    stored = training["boundaries"][state["epoch"] - 1]
    loaded = {k: stored[k] for k in _FIELDS}
    _require(digest(loaded) == digest(state), "Wrong selected state on reload")
    predictions, batches = _predict(
        ValidationStub(), loaded, ordered_members("validation"), inputs
    )
    _require(
        digest(batches) == digest(row["batches"])
        and digest(dict(**_ticket(), predictions=predictions)) == row["seal_sha256"],
        "Reloaded scores or member order differ",
    )
    return loaded


def _identity(run_id, state, training_pin, series_pin, ledger_pin, selected_pin):
    identity = dict(
        **_meta("selected-state", run_id),
        **state,
        training_sha256=training_pin,
        validation_sha256=series_pin,
        ledger_sha256=ledger_pin,
        selected_seal_sha256=selected_pin,
    )
    return dict(**identity, binding=digest(identity))


def select(
    series,
    series_pin,
    training,
    training_pin,
    *,
    run_id,
    load_private=sources.synthetic_private,
):
    """评分侧一次性验封所有轮次，随后仅允许关联 F02 的验证标签。"""
    snapshot = deepcopy(series)
    states = _checked(snapshot, series_pin, training, training_pin, run_id)
    labels = deepcopy(load_private("validation"))
    ledger = []
    for i, row in enumerate(snapshot["epochs"], 1):
        scored = sources.score(row["seal"], row["seal_sha256"], lambda split: labels)
        ledger.append(dict(epoch=i, **_count(scored)))
    maximum = max(item["correct"] for item in ledger)
    ties = [item["epoch"] for item in ledger if item["correct"] == maximum]
    best = ties[0]
    chosen = snapshot["epochs"][best - 1]
    loaded = _reload(
        training, training_pin, states[best - 1], chosen, snapshot["observations"]
    )
    identity = _identity(
        run_id, loaded, training_pin, series_pin, digest(ledger), chosen["seal_sha256"]
    )
    report = dict(
        **_meta("selection", run_id),
        ledger=ledger,
        ties=ties,
        epoch=best,
        validation_events=len(ledger) * _N,
        validation_batches=sum(len(x["batch_correct"]) for x in ledger),
        reloaded_members=_N,
        identity=identity,
        identity_sha256=digest(identity),
    )
    return report, digest(report)


def review(
    report,
    report_pin,
    series,
    series_pin,
    training,
    training_pin,
    *,
    run_id,
    load_private=sources.synthetic_private,
):
    """受控侧重新验封、复算整数账本和重载结果，返回只供 F10 使用的身份与独立摘要。"""
    _require(
        type(report) is dict
        and type(report_pin) is str
        and digest(report) == report_pin,
        "Bad external selection pin",
    )
    checked, expected = select(
        series,
        series_pin,
        training,
        training_pin,
        run_id=run_id,
        load_private=load_private,
    )
    _require(
        checked == report and expected == report_pin,
        "Selection ledger, chosen state or identity changed",
    )
    return checked["identity"], checked["identity_sha256"]


def verify_identity(identity, pin, *, run_id, purpose="synthetic-Verify"):
    """F10 只接受独立保管的交接摘要。此接口不读标签或训练资料，不发放正式凭据。"""
    _require(purpose == "synthetic-Verify", "No Formal or historical model admission")
    item = deepcopy(identity)
    _require(
        type(item) is dict and type(pin) is str and digest(item) == pin,
        "Bad independent identity pin",
    )
    _require(
        type(run_id) is str and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", run_id),
        "Invalid run id",
    )
    epoch = item.get("epoch")
    _require(
        type(epoch) is int
        and 1 <= epoch <= _EPOCHS
        and type(item.get("steps")) is int
        and item["steps"] == 170 * epoch,
        "Invalid selected epoch or step",
    )
    pins = (
        "training_sha256",
        "validation_sha256",
        "ledger_sha256",
        "selected_seal_sha256",
    )
    for key in (*_FIELDS[2:], *pins):
        _require(
            type(item.get(key)) is str and re.fullmatch("[a-f0-9]{64}", item[key]),
            f"Missing or invalid {key}",
        )
    state = {k: item[k] for k in _FIELDS}
    expected = _identity(run_id, state, *(item[k] for k in pins))
    _require(
        digest(expected) == pin, "Wrong handoff binding, run, scope or implementation"
    )
    return item
