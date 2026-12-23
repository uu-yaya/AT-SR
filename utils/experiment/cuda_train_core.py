"""正式训练与纯合成验收共用的单张 T4、FP32 含球 MP-GCN 路径。"""

from io import BytesIO
import math
import os
import platform
import random
from uuid import uuid4

import numpy as np
import scipy
import torch
from torch.utils.data import DataLoader

from utils.io import need, sha
from .mpgcn_contract import contract
from .mpgcn_fixed_validation import digest
from .mpgcn_verify import ROOT, config, version
from .pad_contract import checked_bytes
from .predict import mpgcn_direct as direct
from .predict.handoff import only
from .predict.mpgcn_schedule import optimizer_for, plan
from .predict.mpgcn_validation import records

SHAPE = (4, 4, 20, 216, 1)
SIZES = [16] * 48 + [5]
DEVICE = torch.device("cuda:0")
SEED = 1
WORKSPACE = ":4096:8"


def settings():
    """进程级设置，调用前不能已有 CUDA 工作区或活动随机流。"""
    need(not torch.cuda.is_initialized(), "Start a dedicated CUDA process")
    need(
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", WORKSPACE) == WORKSPACE,
        "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python",
    )
    need(
        torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "Exactly one visible CUDA T4 required",
    )
    gpu = torch.cuda.get_device_properties(DEVICE)
    need(
        gpu.name in {"Tesla T4", "NVIDIA T4"} and (gpu.major, gpu.minor) == (7, 5),
        "T4 required",
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    need(
        torch.get_default_device().type == "cpu"
        and torch.get_default_dtype() == torch.float32
        and not torch.is_autocast_enabled("cuda")
        and torch.backends.cudnn.is_available()
        and torch.backends.cudnn.enabled
        and torch.get_float32_matmul_precision() == "highest",
        "Expected CPU initialization and native FP32 cuDNN",
    )
    cfg, spec, schedule = config(), contract(), plan()
    need(
        cfg["seed"] == SEED
        and cfg["dataset_args"]["transform"] is False
        and spec["shape"] == list(SHAPE)
        and schedule
        == dict(
            steps=170, epochs=65, warmup=850, total=11050, base=0.1, validation=SIZES
        ),
        "Registered experiment mismatch",
    )
    return dict(
        config=cfg,
        contract=spec,
        schedule=schedule,
        workers=0,
        sampler="torch.randperm CPU, seed 1, one independent stream",
        loss="cross_entropy_mean",
        precision="float32",
        deterministic=True,
        tf32=False,
        amp=False,
        benchmark=False,
        cublas=WORKSPACE,
        threads=1,
        python=platform.python_version(),
        torch=str(torch.__version__),
        platform=platform.platform(),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        device=gpu.name,
        capability=[7, 5],
        total_memory=gpu.total_memory,
        numpy=np.__version__,
        scipy=scipy.__version__,
        code=version(
            "utils/experiment/cuda_train_core.py",
            "utils/experiment/cuda_train.py",
            "utils/experiment/mpgcn_fixed_validation.py",
            "utils/experiment/mpgcn_updates.py",
            "utils/experiment/predict/handoff.py",
            "utils/experiment/predict/mpgcn_validation.py",
            "utils/experiment/predict/mpgcn_schedule.py",
            "models/mpgcn/scheduler/__init__.py",
            "models/mpgcn/scheduler/lr_schedulers.py",
        ),
    )


def memory():
    free, total = torch.cuda.mem_get_info(DEVICE)
    return dict(
        free=free,
        total=total,
        peak_allocated=torch.cuda.max_memory_allocated(DEVICE),
        peak_reserved=torch.cuda.max_memory_reserved(DEVICE),
    )


def rate(step):
    need(type(step) is int and 0 <= step <= 11050, "Invalid update position")
    if step < 850:
        return 0.1 * step / 850
    return 0.05 * (1 + math.cos(math.pi * (step - 850) / 10200))


def save_state(path, state):
    stage = path.with_suffix("." + uuid4().hex + ".tmp")
    with stage.open("xb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    stage.replace(path)
    return sha(path)


def load_state(path, pin):
    return torch.load(
        BytesIO(checked_bytes(path, pin)), map_location="cpu", weights_only=True
    )


def cpu_copy(obj):
    """只存独立 CPU 张量和安全标量，非预热步学习率原为 numpy.float64。"""
    if isinstance(obj, torch.Tensor):
        x = obj.detach().to("cpu", copy=True)
        need(
            not x.is_floating_point()
            or (x.dtype == torch.float32 and np.isfinite(x.numpy()).all()),
            "Invalid state tensor",
        )
        return x
    if isinstance(obj, dict):
        return {k: cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return type(obj)(cpu_copy(v) for v in obj)
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def state_summary(state):
    return {k: digest(state[k]) for k in ("model", "optimizer", "scheduler", "rng")}


def batches(n, sampler, loader):
    order = torch.randperm(n, generator=sampler).tolist()
    return order, DataLoader(
        range(n), sampler=order, generator=loader, num_workers=0, batch_size=16
    )


class Engine:
    def __init__(self):
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        self.sampler = torch.Generator().manual_seed(SEED)
        self.loader = torch.Generator().manual_seed(SEED)
        self.net = direct.initialize().to(DEVICE).train()
        self.opt, self.clock = optimizer_for(self.net.parameters())
        self.params = [p for p in self.net.parameters() if p.requires_grad]
        need(not self.opt.state and self.check_clock(0) == 0, "Need fresh SGD")

    def check_clock(self, step):
        lr = float(self.opt.param_groups[0]["lr"])
        need(
            self.clock.last_epoch == step
            and self.clock.get_last_lr() == [lr]
            and abs(lr - rate(step)) <= 1e-15,
            f"Learning rate mismatch at {step}",
        )
        return lr

    def snapshot(self, identity):
        engine, values, *rest = np.random.get_state()
        rng = dict(
            python=random.getstate(),
            numpy=(engine, values.tolist(), *rest),
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(DEVICE),
            sampler=self.sampler.get_state(),
            loader=self.loader.get_state(),
        )
        step = self.clock.last_epoch
        self.check_clock(step)
        need(
            self.net.training
            and (step == 0 or set(self.opt.state) == set(self.params)),
            "Incomplete training state or momentum",
        )
        return cpu_copy(
            dict(
                identity=identity,
                step=step,
                model=self.net.state_dict(),
                optimizer=self.opt.state_dict(),
                scheduler=self.clock.state_dict(),
                rng=rng,
            )
        )

    def restore(self, state, identity, step, expected):
        need(
            state["identity"] == identity
            and state["step"] == step
            and state_summary(state) == expected,
            "Foreign or incomplete checkpoint",
        )
        self.net.load_state_dict(state["model"], strict=True)
        self.opt.load_state_dict(state["optimizer"])
        self.clock.load_state_dict(state["scheduler"])
        self.check_clock(step)
        rng = state["rng"]
        engine, values, *rest = rng["numpy"]
        random.setstate(rng["python"])
        np.random.set_state((engine, np.array(values, dtype=np.uint32), *rest))
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state(rng["cuda"], DEVICE)
        self.sampler.set_state(rng["sampler"])
        self.loader.set_state(rng["loader"])
        need(
            digest(state) == digest(self.snapshot(identity)), "State changed on reload"
        )

    def update(self, x, y, step):
        lr = self.check_clock(step)
        need(
            x.shape == (16, *SHAPE)
            and x.dtype == torch.float32
            and y.shape == (16,)
            and y.dtype == torch.long
            and self.net.training
            and not torch.is_autocast_enabled("cuda"),
            "Invalid training batch or mode",
        )
        self.opt.zero_grad(set_to_none=True)
        logits, _ = self.net(x.to(DEVICE))
        need(
            logits.shape == (16, 8) and logits.dtype == torch.float32, "Invalid output"
        )
        loss = torch.nn.functional.cross_entropy(logits, y.to(DEVICE), reduction="mean")
        loss.backward()
        need(all(p.grad is not None for p in self.params), "Missing gradient")
        gradients = torch.cat([p.grad.reshape(-1) for p in self.params])
        need(
            (torch.isfinite(loss) & torch.isfinite(gradients).all()).item(),
            "Non-finite loss or gradient",
        )
        self.opt.step()
        self.clock.step()
        self.check_clock(step + 1)
        return dict(step=step, lr=lr, loss=loss.item(), input_sha256=digest(x))


def blind(net, keys, values):
    """接收有序无标签数据。每批 16 件，尾批重复最后一件，裁回后才返回。"""
    need(
        len(keys) == len(values) and len(set(keys)) == len(keys) and keys,
        "Invalid keys",
    )
    was_training = net.training
    net.eval()
    rows = []
    try:
        with torch.inference_mode(), only(ROOT / "uv.lock"):
            for start in range(0, len(keys), 16):
                x = values[start : start + 16]
                size = len(x)
                if size < 16:
                    x = torch.cat((x, x[-1:].expand(16 - size, *x.shape[1:])))
                s, _ = net(x.to(DEVICE))
                need(
                    s.shape == (16, 8)
                    and s.dtype == torch.float32
                    and torch.isfinite(s).all().item(),
                    "Invalid FP32 validation output",
                )
                rows.extend(records(keys[start : start + size], s[:size].cpu()))
    finally:
        net.train(was_training)
    return rows
