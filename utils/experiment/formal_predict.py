"""只接收核准的模型、匿名成员与已验封 FP32 观测。不得传入标签、条件或选择信息。"""

from io import BytesIO
import os
import platform
import sys
import numpy as np
import torch
from utils.io import need, bits
from .mpgcn_fixed_validation import digest
from .pad_contract import checked_bytes, checked_json
from .inputs.build import fingerprint
from .predict import mpgcn_direct as direct
from .predict.handoff import only
from .predict.mpgcn_validation import records
from .mpgcn_contract import contract

SHAPE = (4, 4, 20, 216, 1)


def settings():
    need(
        sys.byteorder == "little"
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0"
        and os.environ.get("PYTORCH_MPS_FAST_MATH", "0") == "0"
        and torch.get_float32_matmul_precision() == "highest"
        and torch.get_default_dtype() == torch.float32
        and not torch.is_autocast_enabled("mps"),
        "Requires native Apple MPS and full FP32",
    )
    torch.set_num_threads(4)
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        gpu="mps",
        torch=str(torch.__version__),
        numpy=np.__version__,
        cpu_threads=torch.get_num_threads(),
        device_name=torch.backends.mps.get_name()
        if hasattr(torch.backends.mps, "get_name")
        else platform.machine(),
        batch=16,
        precision="float32",
        autocast=False,
        training=False,
        inputs="JVBM",
        ball=True,
        pad="repeat last and crop",
        fast_math=False,
        mps_fallback=False,
    )


def snapshot(net):
    need(
        not any(m.training for m in net.modules())
        and not any(p.requires_grad for p in net.parameters()),
        "Unfrozen model",
    )
    return dict(
        state=digest(net.state_dict()),
        parameters=digest(dict(net.named_parameters())),
        buffers=digest(dict(net.named_buffers())),
    )


def restore(folder, identity, state):
    for name in ("identity.json", "model.pt"):
        need((folder / name).stat().st_mode & 0o222 == 0, "Writable delivery")
    doc = checked_json(folder / "identity.json", identity)
    need(
        doc["mode"] == "Formal"
        and doc["formal_eligible"] is True
        and doc["strict_reload"] is True
        and doc["total_updates"] == 11050
        and doc["validation_events"] == 50245
        and doc["contract"] == contract()
        and doc["approval"]
        == fingerprint({k: v for k, v in doc.items() if k != "approval"}),
        "Wrong delivery identity",
    )
    weights = torch.load(
        BytesIO(checked_bytes(folder / "model.pt", doc["model_sha256"])),
        map_location="cpu",
        weights_only=True,
    )
    need(digest(weights) == state, "Wrong selected state")
    net = direct.initialize()
    net.load_state_dict(weights, strict=True)
    net = net.eval().requires_grad_(False)
    seal = snapshot(net)
    need(seal["state"] == state, "CPU state mismatch")
    net.to("mps")
    need(snapshot(net) == seal, "Device copy changed state")
    return net, seal


def pad(x):
    n = len(x)
    need(
        0 < n <= 16
        and x.shape == (n, *SHAPE)
        and x.dtype == torch.float32
        and x.device.type == "cpu",
        "Bad physical batch",
    )
    return x if n == 16 else torch.cat([x, x[-1:].expand(16 - n, *SHAPE)])


def forward(net, x):
    return net(x.to("mps"))[0].cpu()


def run(net, tokens, data):
    need(len(tokens) == len(set(tokens)) == len(data), "Ambiguous input members")
    rows = []
    inputs = []
    actual = []
    with torch.inference_mode():
        for i in range(0, len(tokens), 16):
            members = tokens[i : i + 16]
            chunk = pad(data[i : i + 16])
            result = forward(net, chunk)
            torch.mps.synchronize()
            need(
                result.shape == (16, 8) and torch.isfinite(result).all().item(),
                "Invalid model output",
            )
            rows.extend(records(members, result[: len(members)]))
            actual.append(bits(chunk.numpy()))
            inputs.extend(bits(v) for v in chunk[: len(members)].numpy())
    return dict(rows=rows, physical_input=actual, inputs=inputs)


def blind(net, public, path):
    need(
        set(public) == {"tokens", "sha256"} and len(public["tokens"]) == 1337,
        "Unexpected anonymous input",
    )
    with only(path):
        payload = checked_bytes(path, public["sha256"])
        values = torch.from_numpy(
            np.frombuffer(payload, dtype="<f4").reshape(1337, *SHAPE).copy()
        )
        del payload
        need(bits(values.numpy()) == public["sha256"], "Input differs in memory")
        output = run(net, public["tokens"], values)
        need(bits(values.numpy()) == public["sha256"], "Prediction modified its input")
        return output
