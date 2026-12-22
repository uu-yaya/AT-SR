"""V07。先整体核验两个盲预测及状态绑定，再关联固定的验证标签。"""

from utils.io import need, save, sha
from utils.readers import volleyball_validation as labels
from utils.readers.volleyball_roster import activity
from .. import mpgcn_fixed_validation as control, mpgcn_updates as fmt
from ..inputs import mpgcn_fixed as fixed, mpgcn_roster
from ..inputs.build import fingerprint
from ..mpgcn_verify import version
from ..pad_contract import checked_bytes, checked_json, key
from ..predict import mpgcn_batch, mpgcn_direct as direct
from ..predict.handoff import only


def unseal(source, seal_sha256, training, receipt_sha256):
    data = checked_json(source.absolute(), seal_sha256)
    need(
        data.get("schema") == "atsr.mpgcn.verify.v1"
        and data.get("entry") == control.ENTRY
        and data.get("scope") == control.SCOPE
        and data.get("mode") == "Verify"
        and data.get("formal") is False
        and data.get("ok") is True,
        "Expected sealed Verify validation",
    )
    rows = data["members"]
    fixed.validate("validation", rows)
    state, ctx = fmt.training_state(training, receipt_sha256)
    need(
        fingerprint(control.context(state, ctx, receipt_sha256, rows))
        == fingerprint(data["validation"]),
        "Validation context differs",
    )
    passes = data["passes"]
    x = passes[0]["input"]
    need(
        x
        == dict(
            shape=[16, *direct.mpgcn_direct.SHAPE], dtype="<f4", sha256=key(x["sha256"])
        ),
        "Wrong validation tensor",
    )
    keys = [mpgcn_batch.name(r) for r in rows]
    comparison = control.compare(passes, keys, control.snapshot(state), x)
    need(
        fingerprint(comparison) == fingerprint(data["comparison"]),
        "Validation comparison differs",
    )
    return rows, passes[0]["rows"]


def registration(p0, rows):
    part = mpgcn_roster.read_split(p0.absolute(), "validation")
    need(
        rows == fixed.select({"partitions": {"validation": part}}, "validation"),
        "Validation roster mismatch",
    )
    digests: dict[int, str] = {}
    for r in part["rows"][: len(rows)]:
        v, h = r["video"], key(r["hashes"]["labels"])
        need(digests.setdefault(v, h) == h, "Inconsistent annotation registration")
    return dict(
        identity=part["p0"],
        artifact_sha256=part["artifact_sha256"],
        members=fingerprint(rows),
        sources={str(v): h for v, h in digests.items()},
    )


def collect(root, rows, registration):
    root = root.absolute()
    found = {}
    audit = []
    for video, h in registration["sources"].items():
        v = int(video)
        anchors = [r["anchor"] for r in rows if r["video"] == v]
        path = root / video / "annotations.txt"
        with only(path):
            raw = checked_bytes(path, h)
            found[v] = labels.fields(raw, v, anchors)
        audit.append(dict(video=v, sha256=h, bytes=len(raw), decoded=len(anchors)))
    return dict(
        registration=registration,
        audit=audit,
        targets=[found[r["video"]][r["anchor"]] for r in rows],
    )


def match(binding, registered, rows, predictions):
    need(
        fingerprint(binding["registration"]) == fingerprint(registered),
        "Validation label source differs",
    )
    correct = 0
    for member, target, pred in zip(rows, binding["targets"], predictions, strict=True):
        v, a = member["video"], member["anchor"]
        name = mpgcn_batch.name(member)
        need(
            type(target["video"]) is int
            and type(target["anchor"]) is int
            and (target["video"], target["anchor"]) == (v, a)
            and pred["member"] == name
            and type(target["field"]) is str
            and len(target["field"].split()) == 1
            and type(target["target"]) is int
            and target["target"]
            == activity("validation", v, a, f"{a}.jpg {target['field']}"),
            f"{name}: invalid activity binding",
        )
        correct += int(pred["prediction"] == target["target"])
    return correct


def verify(
    source,
    *,
    out,
    seal_sha256,
    training,
    receipt_sha256,
    p0,
    annotations=None,
    binding=None,
    binding_sha256=None,
):
    out.chmod(0o700)
    need(
        (annotations is None) != (binding is None)
        and (binding is None) == (binding_sha256 is None),
        "Choose one trusted label source",
    )
    rows, predictions = unseal(source, seal_sha256, training, receipt_sha256)
    registered = registration(p0, rows)
    if binding is None:
        proof = collect(annotations, rows, registered)
        binding = out / "activity.json"
        save(binding, proof)
        binding_sha256 = sha(binding)
    else:
        proof = checked_json(binding.absolute(), binding_sha256)
    correct = match(proof, registered, rows, predictions)
    return dict(
        seal_sha256=seal_sha256,
        binding=str(binding),
        binding_sha256=binding_sha256,
        decoded=0 if annotations is None else len(rows),
        denominator=len(rows),
        correct=correct,
        completed_epochs=0,
        selection=False,
        formal_eligible=False,
        version=version(
            "utils/experiment/scoring/mpgcn_fixed_validation.py",
            "utils/readers/volleyball_validation.py",
        ),
    )
