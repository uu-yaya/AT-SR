"""V14。下游只持有模型、推理身份和独立保存的身份摘要。"""

from hashlib import sha256
import json

from utils.io import need
from .. import mpgcn_series as spec
from ..inputs.build import fingerprint
from ..mpgcn_verify import version
from ..pad_contract import checked_bytes, key
from .handoff import only


def identity(head, epoch, model_sha256, evidence_id):
    need(type(epoch) is int and 1 <= epoch <= head["epochs"], "Invalid model epoch")
    original = spec.checkpoint(spec.Probe(head["scenario"], epoch), head, epoch)
    need(
        sha256(wire(original)).hexdigest() == model_sha256,
        "Unregistered synthetic state, historical weight or repackaged file",
    )
    info = dict(
        reader=fingerprint(version("utils/experiment/predict/mpgcn_frozen.py")),
        schema="atsr.verify.synthetic.inference.v1",
        mode="Verify",
        formal_eligible=False,
        run=head["run"],
        scenario=head["scenario"],
        model=head["model"],
        epoch=epoch,
        dtype=head["dtype"],
        contract=head["contract"],
        header_id=fingerprint(head),
        model_sha256=key(model_sha256),
        evidence_id=key(evidence_id),
    )
    # 批准范围包括精确的获选模型身份，不向预测端分发复核明细。
    return dict(**info, approval=fingerprint(info))


def wire(doc):
    """对应 utils.io.save 的唯一交付编码，拒绝重复键、额外字段和重封装。"""
    return (
        json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode()


def receive(source, identity_sha256, *, purpose):
    need(purpose == "Verify", "No approved Formal P5 model. P6 inference is blocked")
    path = source.absolute()
    need(path.name == "identity.json", "Expected the inference identity")
    with only(path):
        raw = checked_bytes(path, key(identity_sha256))
        info = json.loads(raw)
        need(
            type(info) is dict
            and info.get("mode") == "Verify"
            and info.get("formal_eligible") is False,
            "Not a synthetic Verify identity",
        )
    head = spec.header(info["run"], info["scenario"])
    expected = identity(head, info["epoch"], info["model_sha256"], info["evidence_id"])
    need(
        info["approval"] == expected["approval"],
        "Model differs from selection approval",
    )
    need(raw == wire(expected), "Inference identity or graph contract differs")
    model = path.with_name("model.json")
    with only(model):
        data = checked_bytes(model, info["model_sha256"])
        snapshot = json.loads(data)
        need(data == wire(snapshot), "Repackaged model")
        net = spec.restore(snapshot, head, info["epoch"])
        net.requires_grad_(False)
    return net, expected


def load(source, identity_sha256, *, purpose):
    """调用方必须显式声明用途。没有获准的正式路径，不搜索或训练替代模型。"""
    return receive(source, identity_sha256, purpose=purpose)[0]


def verify(source, *, identity_sha256, require_formal=False, out=None):
    net, info = receive(
        source, identity_sha256, purpose="Formal" if require_formal else "Verify"
    )
    need(
        not net.training and all(not p.requires_grad for p in net.parameters()),
        "Expected read-only evaluation state",
    )
    return dict(
        run=info["run"],
        epoch=info["epoch"],
        identity_sha256=identity_sha256,
        model_sha256=info["model_sha256"],
        strict_reload=True,
        formal_eligible=False,
        parameters=list(dict(net.named_parameters())),
        buffers=list(dict(net.named_buffers())),
    )
