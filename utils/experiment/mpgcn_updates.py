"""V05 的运行约束和状态文件。仅用于同一固定批的两次更新。"""

import platform
import random
from contextlib import contextmanager
from io import BytesIO

import numpy as np
import torch

from utils.io import need
from utils.readers.volleyball_roster import CLASSES

from .inputs import mpgcn_fixed as fixed
from .inputs.build import fingerprint
from .inputs.manifests import content
from .mpgcn_verify import config, version
from .pad_contract import checked_bytes, checked_json, key
from .predict import mpgcn_direct as direct

BATCH = "batch.pt"
FILES = ("state-0.pt", "step-1.pt", "state-1.pt", "step-2.pt", "state-2.pt")


@contextmanager
def seeded():
    """只初始化 CPU。离开核验范围时恢复调用方状态。"""
    seed = config()["seed"]
    need(type(seed) is int and seed == 1, "Expected seed 1")
    need(
        torch.get_default_dtype() == torch.float32
        and torch.get_default_device().type == "cpu"
        and not torch.is_autocast_enabled("cpu"),
        "Expected CPU float32",
    )
    py_state, np_state = random.getstate(), np.random.get_state()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            yield
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn)
            torch.set_num_threads(threads)
            random.setstate(py_state)
            np.random.set_state(np_state)


def settings():
    cfg, src = direct.network_spec()
    return dict(
        schema="atsr.mpgcn.two-steps.v1",
        mode="Verify",
        formal=False,
        formal_eligible=False,
        completed_epochs=0,
        resume=False,
        pretrained=False,
        steps=2,
        config=cfg,
        seed=cfg["seed"],
        classes=list(CLASSES),
        loss="cross_entropy_mean",
        sampling="train CPU randperm prefix reused twice",
        workers=0,
        runtime=dict(
            device="cpu",
            dtype="float32",
            threads=torch.get_num_threads(),
            interop_threads=torch.get_num_interop_threads(),
            deterministic=torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
            mkldnn_available=torch.backends.mkldnn.is_available(),
            mkldnn_enabled=torch.backends.mkldnn.enabled,
            matmul=torch.get_float32_matmul_precision(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            python=platform.python_version(),
            platform=platform.platform(),
            build=torch.__config__.show(),
        ),
        upstream=src["upstream_git"],
        version=version(
            direct.PROVENANCE,
            "atsr/recognizers/mpgcn_direct.py",
            "atsr/observations.py",
            "models/mpgcn/dataset/atsr_feeders/volleyball.py",
            "models/mpgcn/scheduler/__init__.py",
            "models/mpgcn/scheduler/lr_schedulers.py",
            "utils/experiment/mpgcn_updates.py",
            "utils/experiment/predict/mpgcn_updates.py",
            "utils/experiment/predict/mpgcn_schedule.py",
            "utils/experiment/predict/mpgcn_direct.py",
            "utils/experiment/predict/mpgcn_batch.py",
            "utils/experiment/inputs/mpgcn_supervision.py",
            "utils/readers/volleyball_supervision.py",
        ),
    )


def tensor_info(t):
    return content(t.detach().cpu().numpy())


def finite(t, name):
    need(
        isinstance(t, torch.Tensor)
        and t.device.type == "cpu"
        and torch.isfinite(t).all().item(),
        f"Invalid or non-finite {name}",
    )


def check_batch(x, y):
    need(
        len(x) == 16
        and x.dtype == torch.float32
        and y.shape == (16,)
        and y.dtype == torch.long
        and y.min() >= 0
        and y.max() < len(CLASSES),
        "Invalid supervised batch",
    )
    finite(x, "input")
    finite(y, "target")


def load(root, name, hashes):
    need(name in (*FILES, BATCH), "Unexpected update file")
    raw = checked_bytes(root / name, hashes[name])
    return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)


def save_state(root, name, data):
    with (root / name).open("xb") as f:
        torch.save(data, f)
    (root / name).chmod(0o600)


def identity(context):
    return dict(
        run=context["run"],
        mode="Verify",
        kind="two-steps",
        formal_eligible=False,
        context_sha256=fingerprint(context),
    )


def receipt(source, digest):
    """仅检查受信回执与运行约束，不打开监督文件。调用方置于 seeded 环境中。"""
    need(source.name == "verification.json", "Expected verification receipt")
    doc = checked_json(source.absolute(), digest)
    need(
        doc.get("schema") == "atsr.mpgcn.verify.v1"
        and doc.get("mode") == "Verify"
        and doc.get("formal") is False
        and doc.get("scope") == "registered-train"
        and doc.get("ok") is True
        and doc.get("entry") == "--mpgcn-two-steps",
        "Not a fixed training Verify receipt",
    )
    ctx = doc["context"]
    need(
        set(ctx)
        == {
            "run",
            "settings",
            "train",
            "batch_id",
            "ticket_id",
            "input",
            "supervision",
            "batch_sha256",
        }
        and ctx["run"] == source.parent.name
        and ctx["batch_id"] == fixed.IDS["train"]
        and fingerprint(ctx["settings"]) == fingerprint(settings()),
        "Training identity or version differs",
    )
    need(
        set(doc["files"]) == {*FILES, BATCH, "training.json"}
        and doc["files"]["training.json"] == ctx["supervision"]
        and doc["files"][BATCH] == ctx["batch_sha256"]
        and doc["checkpoint_sha256"] == doc["files"]["state-2.pt"],
        "Invalid update file registration",
    )
    for value in doc["files"].values():
        key(value)
    return doc


def training_state(source, receipt_sha256):
    """只读第二步模型与运行身份。下游验证不需要打开训练监督和梯度。"""
    with seeded():
        doc = receipt(source, receipt_sha256)
    state = load(source.absolute().parent, "state-2.pt", doc["files"])
    header = identity(doc["context"])
    need(
        state["step"] == 2 and all(state[k] == v for k, v in header.items()),
        "Invalid step-two identity",
    )
    return state, doc["context"]
