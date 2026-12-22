"""V07 控制端。从 V05 第二步只读加载，验证不能改变训练状态。"""

from io import BytesIO

import numpy as np
import torch

from utils.io import need
from utils.readers.volleyball_roster import CLASSES
from . import mpgcn_updates as fmt
from .inputs import mpgcn_fixed as fixed
from .inputs.build import fingerprint
from .mpgcn_verify import ROOT, version
from .pad_contract import key
from .predict import mpgcn_batch, mpgcn_direct as direct
from .predict.handoff import only
from .predict.mpgcn_fixed_validation import blind
from .predict.mpgcn_schedule import optimizer_for
from .predict.mpgcn_validation import records

SCOPE = "registered-validation"
ENTRY = "--mpgcn-validate-fixed"
PRECISION = dict(
    device="cpu", dtype="float32", atol=0, rtol=0, method="ordered exact, first argmax"
)


def digest(state):
    """按值求摘要，忽略张量地址、设备内存布局和存档容器信息。"""

    def canonical(x):
        if isinstance(x, torch.Tensor):
            return fmt.tensor_info(x)
        if isinstance(x, dict):
            return {str(k): canonical(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [canonical(v) for v in x]
        return x

    return fingerprint(canonical(state))


def summary(model, parameters, buffers, opt, clock):
    return dict(
        step=clock["last_epoch"],
        parameters=digest({k: model[k] for k in parameters}),
        buffers=digest({k: model[k] for k in buffers}),
        optimizer=digest(opt),
        momentum=digest({k: v["momentum_buffer"] for k, v in opt["state"].items()}),
        scheduler=digest(clock),
    )


def snapshot(state):
    return summary(
        state["model"],
        state["parameters"],
        state["buffers"],
        state["optimizer"],
        state["scheduler"],
    )


def evaluate(state, keys, x, *, roundtrip=False):
    reference = snapshot(state)
    net = direct.initialize()
    model = state["model"]
    if roundtrip:
        # 只对同一状态作内存序列化，不产生新的可续训凭据。
        stream = BytesIO()
        torch.save(model, stream)
        stream.seek(0)
        model = torch.load(stream, map_location="cpu", weights_only=True)
    for name, tensor in net.state_dict().items():
        t = model[name]
        need(
            t.shape == tensor.shape and t.dtype == tensor.dtype, f"Invalid state {name}"
        )
        fmt.finite(t, name)
    net.load_state_dict(model, strict=True)
    params = list(dict(net.named_parameters()))
    buffers = list(dict(net.named_buffers()))
    need(
        params == state["parameters"]
        and buffers == state["buffers"]
        and [k for k, p in net.named_parameters() if p.requires_grad]
        == state["trainable"],
        "Parameter or buffer registration differs",
    )
    opt, clock = optimizer_for(net.parameters())
    opt.load_state_dict(state["optimizer"])
    clock.load_state_dict(state["scheduler"])

    def current():
        return summary(
            net.state_dict(), params, buffers, opt.state_dict(), clock.state_dict()
        )

    before = current()
    need(
        before == reference
        and clock.last_epoch == state["step"] == 2
        and clock.get_last_lr() == [g["lr"] for g in opt.param_groups]
        and len(opt.state) == len(state["trainable"]),
        "Reloaded state differs",
    )
    net.train()
    need(all(m.training for m in net.modules()), "Expected training mode")
    try:
        net.eval()
        with only(ROOT / "uv.lock"), direct.direct_only(), torch.inference_mode():
            result = blind(net, tuple(keys), x)
    finally:
        net.train()
    need(all(m.training for m in net.modules()), "Training mode not restored")
    after = current()
    need(before == after, "Validation changed training state")
    return dict(**result, before=before, after=after, restored_train=True)


def compare(passes, keys, expected, input_info):
    need(
        len(passes) == 2 and len(keys) == len(set(keys)) == 16,
        "Expected two fixed passes",
    )
    for i, record in enumerate(passes, 1):
        rows = record["rows"]
        need(len(rows) == 16, f"Pass {i}: wrong validation batch size")
        values = torch.tensor([r["scores"] for r in rows], dtype=torch.float32)
        required = records(keys, values)
        for name, act, ref in zip(keys, rows, required, strict=True):
            need(fingerprint(act) == fingerprint(ref), f"Pass {i}: invalid row {name}")
        template = dict(
            input=input_info,
            rows=required,
            eval=True,
            grad=False,
            before=expected,
            after=expected,
            restored_train=True,
        )
        need(
            fingerprint(record) == fingerprint(template),
            f"Pass {i}: state or input differs",
        )
    for name, a, b in zip(keys, passes[0]["rows"], passes[1]["rows"], strict=True):
        need(fingerprint(a) == fingerprint(b), f"Reload changed prediction at {name}")
    return dict(max_abs=0.0, scalars=16 * len(CLASSES), different_predictions=0)


def context(state, ctx, receipt_sha256, rows):
    return dict(
        policy=PRECISION,
        run=state["run"],
        training_sha256=key(receipt_sha256),
        context_sha256=state["context_sha256"],
        step=state["step"],
        runtime=ctx["settings"]["runtime"],
        classes=list(CLASSES),
        input_ticket=fingerprint(fixed.document("validation", rows)),
        batch_id=fixed.IDS["validation"],
        formal_eligible=False,
        completed_epochs=0,
        selection=False,
        validation_batches=1,
        labels_read=0,
        version=version(
            "utils/experiment/mpgcn_fixed_validation.py",
            "utils/experiment/predict/mpgcn_fixed_validation.py",
            "utils/experiment/predict/mpgcn_validation.py",
        ),
    )


def verify(source, *, training, receipt_sha256, out):
    out.chmod(0o700)
    with fmt.seeded():
        members, actual, ref, _ = mpgcn_batch.inputs(source, "validation")
        need(
            actual.dtype == ref.dtype == np.float32 and np.array_equal(actual, ref),
            "Validation differs from direct reference",
        )
        keys = [mpgcn_batch.name(m) for m in members]
        x = torch.from_numpy(actual)
        input_info = fmt.tensor_info(x)
        passes = []
        for i in range(2):
            state, ctx = fmt.training_state(training, receipt_sha256)
            if not i:
                header = context(state, ctx, receipt_sha256, members)
                expected = snapshot(state)
            passes.append(evaluate(state, keys, x, roundtrip=bool(i)))
            need(input_info == fmt.tensor_info(x), "Input changed during validation")
        result = compare(passes, keys, expected, input_info)
    return dict(validation=header, members=members, passes=passes, comparison=result)
