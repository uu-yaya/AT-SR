"""V03–04。只读合成输入，使用作者网络实际接收的张量封存结果。"""

import codecs
import json
from pathlib import Path
import numpy as np
import torch

from atsr.recognizers import mpgcn_direct
from atsr.recognizers.profiles import resource
from utils.io import need, save, sha
from .. import recognition_windows as spec
from ..inputs.build import fingerprint
from ..inputs.manifests import content
from ..mpgcn_verify import config, ROOT, CONFIG
from ..pad_contract import checked_bytes
from . import mpgcn_direct as direct
from .recognition_guard import restricted


# 在命令启动时导入解包所需的编码和资源包。内容读取仍须经过白名单。
codecs.lookup("cp437")
RESOURCES = (resource("mpgcn_epoch50.yaml"), resource("graph.json"))


def implementation():
    # 仅在加载图、核对作者源码和版本时开放这些固定文件。
    need(
        RESOURCES
        == (
            ROOT / "config/recognizers/mpgcn_epoch50.yaml",
            ROOT / "atsr/resources/volleyball/graph.json",
        ),
        "Unexpected configuration location",
    )
    source = json.loads(
        checked_bytes(
            ROOT / direct.PROVENANCE,
            "203ebc4b380affc6b36fef82f5b0affdc3251b4396ab5401e9a9e940d41aeda6",
        )
    )
    return (
        [
            ROOT / p
            for p in (
                "uv.lock",
                direct.PROVENANCE,
                "config/recognizers/mpgcn_epoch50.yaml",
                "atsr/resources/volleyball/graph.json",
                "atsr/observations.py",
                "atsr/recognizers/mpgcn_direct.py",
                "models/mpgcn/dataset/atsr_feeders/volleyball.py",
                "utils/experiment/mpgcn_contract.py",
                "utils/experiment/mpgcn_verify.py",
                "utils/experiment/recognition_windows.py",
                "utils/experiment/recognition_contract.py",
                "config/volleyball/recognition-verify.yaml",
                "utils/experiment/predict/recognition_blind.py",
                "utils/experiment/predict/recognition_guard.py",
                "utils/experiment/predict/mpgcn_frozen.py",
                "utils/experiment/predict/mpgcn_direct.py",
            )
        ]
        + [CONFIG]
        + [ROOT / "models" / Path(name).relative_to("src") for name in source["code"]]
    )


def initialize():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config()["seed"])
        return direct.initialize().eval().requires_grad_(False)


def state(net):
    def digest(items):
        return fingerprint({k: content(v.detach().cpu().numpy()) for k, v in items})

    return dict(
        parameters=digest(net.named_parameters()), buffers=digest(net.named_buffers())
    )


def forward(net, values, plan):
    received: list[np.ndarray] = []
    expected = state(net)

    def versions():
        return tuple((id(t), t._version) for t in (*net.parameters(), *net.buffers()))

    original = versions()

    def frozen(where):
        need(
            torch.is_inference_mode_enabled()
            and not torch.is_grad_enabled()
            and all(not m.training for m in net.modules())
            and all(
                not t.requires_grad and t.grad is None
                for t in (*net.parameters(), *net.buffers())
            )
            and versions() == original
            and state(net) == expected,
            f"Model state, mode or gradient changed {where}",
        )

    def capture(module, args):
        frozen(f"at input to batch {len(received)}")
        need(
            len(args) == 1
            and args[0].dtype == torch.float32
            and args[0].device.type == "cpu",
            "Expected float32 CPU",
        )
        received.append(args[0].detach().numpy().copy())

    hook = net.register_forward_pre_hook(capture)
    logits = []
    features = []
    try:
        for i, row in enumerate(plan):
            start, n = row["start"], row["actual"]
            x = values[start : start + n]
            padded = np.concatenate([x, np.repeat(x[-1:], row["padding"], axis=0)])
            frozen(f"before batch {i}")
            y, _ = net(torch.from_numpy(padded.copy()))
            frozen(f"after batch {i}")
            need(
                len(received) == i + 1 and np.array_equal(received[i], padded),
                f"Unexpected actual network input in batch {i}",
            )
            need(
                y.dtype == torch.float32
                and y.shape == (len(padded), 8)
                and torch.isfinite(y).all().item(),
                f"Invalid network output in batch {i}",
            )
            features.append(received[i][:n])
            logits.append(y[:n].detach().cpu().numpy().copy())
    finally:
        hook.remove()
    return np.concatenate(features), np.concatenate(logits)


def predict(source, *, grant_sha256, out):
    grant_path = source.absolute()
    need(grant_path.name == "grant.json", "Expected opaque grant")
    public = grant_path.parent / "public"
    ticket_path = public / "ticket.json"
    inputs = public / "windows.npz"
    with restricted(grant_path, ticket_path, inputs):
        grant = spec.document(grant_path, grant_sha256)
        ticket = spec.document(ticket_path, grant["ticket_sha256"])
        raw = checked_bytes(inputs, ticket["windows_sha256"])
    with restricted(ROOT / direct.PROVENANCE):
        files = implementation()
    with restricted(*files):
        batch = spec.check_grant(grant, ticket, raw)
        order = spec.members()
        version = spec.predictor_version()
        net = initialize()
    with restricted():
        plan = spec.batches(len(batch), ticket["protocol"]["batch_size"])
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with restricted(), direct.direct_only(), torch.inference_mode():
            before = state(net)
            need(before == ticket["model"], "Unexpected initialized model")
            values = np.stack([mpgcn_direct.streams(**x) for x in batch])
        with restricted(), direct.direct_only(), torch.inference_mode():
            features, logits = forward(net, values, plan)
            for window, actual in zip(batch, features, strict=True):
                direct.check(window, actual)
            need(spec.descriptors(batch, order) == ticket["members"], "Input changed")
            after = state(net)
            need(
                before == after and all(not m.training for m in net.modules()),
                "Model changed",
            )
            rows = spec.records(ticket, features, logits)
    finally:
        torch.set_num_threads(threads)
    # 保存入网现场和当前输入，独立复评分无需原工作缓存或任何网络。
    evidence = out / "forward.npz"
    np.savez_compressed(evidence, features=features, logits=logits)
    (out / "windows.npz").write_bytes(raw)
    path = out / "seal.json"
    save(
        path,
        dict(
            schema=spec.SCOPE,
            grant=grant,
            ticket=ticket,
            version=version,
            forward_sha256=sha(evidence),
            batches=plan,
            before=before,
            after=after,
            eval=True,
            grad=False,
            rows=rows,
        ),
    )
    return dict(
        seal=str(path),
        seal_sha256=sha(path),
        grant_sha256=grant_sha256,
        members=len(rows),
        forward_calls=len(plan),
        padded=sum(b["padding"] for b in plan),
        formal_eligible=False,
    )
