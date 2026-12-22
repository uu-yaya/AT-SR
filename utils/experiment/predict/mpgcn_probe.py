"""V11–12 的可训练合成探针。共享优化器与时钟，不接收外部数据或模型。"""

import platform
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from utils.io import need
from utils.readers.volleyball_roster import CLASSES
from ..inputs.build import fingerprint
from ..mpgcn_fixed_validation import digest
from ..mpgcn_verify import config, version
from .mpgcn_schedule import optimizer_for, plan
from .mpgcn_validation import records


class Probe(torch.nn.Module):
    running: torch.Tensor

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.register_buffer("running", torch.zeros(()))

    def forward(self, x):
        if self.training:
            self.running.lerp_(x[:, 0].mean(), 0.1)
        first = self.weight * x[:, 0] - x[:, 1] - self.running * 0.001
        return torch.cat((first[:, None], x.new_zeros(len(x), len(CLASSES) - 1)), dim=1)


def validation(n):
    # 两组相隔的截距在 18、19 轮形成并列，20 轮可产生新最佳。
    i = torch.arange(n, dtype=torch.float32)
    return torch.stack(
        (
            torch.full_like(i, 0.01),
            torch.where(i < 700, i * 0.000245, 0.184 + (i - 700) * 0.0002),
        ),
        dim=1,
    )


def identity(run):
    cfg = config()
    p = plan()
    return dict(
        run=run,
        mode="Verify",
        synthetic=True,
        formal=False,
        kind="atsr.recovery.probe.v1",
        classes=list(CLASSES),
        config=cfg,
        schedule=p,
        workers=0,
        data=dict(
            train="ordered synthetic integers",
            n=p["steps"] * cfg["dataset_args"]["train_batch_size"],
            validation=digest(validation(sum(p["validation"]))),
            target="class zero",
        ),
        code=version(
            "models/mpgcn/scheduler/__init__.py",
            "models/mpgcn/scheduler/lr_schedulers.py",
            "utils/experiment/mpgcn_updates.py",
            "utils/experiment/mpgcn_fixed_validation.py",
            "utils/experiment/predict/mpgcn_schedule.py",
            "utils/experiment/predict/mpgcn_probe.py",
            "utils/experiment/predict/mpgcn_validation.py",
            "utils/experiment/scoring/mpgcn_validation.py",
            "utils/experiment/mpgcn_boundary.py",
            "utils/experiment/mpgcn_recovery.py",
        ),
        environment=dict(
            platform=platform.platform(),
            python=platform.python_version(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            device="cpu",
            dtype="float32",
            threads=torch.get_num_threads(),
            deterministic=torch.are_deterministic_algorithms_enabled(),
            backend=torch.__config__.show(),
            mkldnn=torch.backends.mkldnn.enabled,
            interop=torch.get_num_interop_threads(),
            matmul=torch.get_float32_matmul_precision(),
        ),
    )


class Trial:
    def __init__(self, meta):
        self.meta = meta
        self.net = Probe()
        self.opt, self.clock = optimizer_for(self.net.parameters())
        self.sampler = torch.Generator().manual_seed(meta["config"]["seed"])
        self.loader = torch.Generator().manual_seed(meta["config"]["seed"])
        self.anchor: str = ""
        self.ledger: list[dict] = []
        self.best: dict = {}

    @property
    def epoch(self):
        return len(self.ledger)

    def rng(self):
        raw = np.random.get_state()
        if not isinstance(raw, tuple):
            raise ValueError("Expected NumPy MT19937 state")
        engine, values, *rest = raw
        return dict(
            python=random.getstate(),
            numpy=(engine, values.tolist(), *rest),
            torch=torch.get_rng_state(),
            sampler=self.sampler.get_state(),
            loader=self.loader.get_state(),
        )

    def restore_rng(self, state):
        engine, values, *rest = state["numpy"]
        random.setstate(state["python"])
        np.random.set_state((engine, np.array(values, dtype=np.uint32), *rest))
        torch.set_rng_state(state["torch"])
        self.sampler.set_state(state["sampler"])
        self.loader.set_state(state["loader"])

    def state(self):
        # 作者余弦倍率在预热后产生 numpy.float64。以等值 Python 双精度存档。
        opt = self.opt.state_dict()
        scheduler = self.clock.state_dict()
        for group in opt["param_groups"]:
            group["lr"] = float(group["lr"])
        scheduler["_last_lr"] = [float(lr) for lr in scheduler["_last_lr"]]
        return dict(
            identity=fingerprint(self.meta),
            epoch=self.epoch,
            step=self.clock.last_epoch,
            model=self.net.state_dict(),
            optimizer=opt,
            scheduler=scheduler,
            rng=self.rng(),
            ledger=self.ledger,
        )

    def updates(self):
        return dict(
            parameters=digest(dict(self.net.named_parameters())),
            buffers=digest(dict(self.net.named_buffers())),
            momentum=digest([m["momentum_buffer"] for m in self.opt.state.values()]),
            optimizer=digest(self.opt.state_dict()),
            scheduler=digest(self.clock.state_dict()),
        )

    def train_epoch(self, interrupt=None):
        self.net.train()
        n = self.meta["data"]["n"]
        order = torch.randperm(n, generator=self.sampler).tolist()
        batches = DataLoader(
            TensorDataset(torch.arange(n)),
            batch_size=self.meta["config"]["dataset_args"]["train_batch_size"],
            sampler=order,
            num_workers=self.meta["workers"],
            generator=self.loader,
        )
        steps = []
        for (ids,) in batches:
            # 每条随机流都实际参与运算，批次既有独立采样器又有加载器。
            noise = random.random() + float(np.random.random()) + torch.rand(()).item()
            values = (
                ids.float() / n
                + torch.rand(len(ids), generator=self.loader)
                + noise
                - 2.5
            )
            x = torch.stack((0.01 + values * 0.00001, torch.zeros_like(values)), dim=1)
            s = self.clock.last_epoch
            lr = self.opt.param_groups[0]["lr"]
            need(self.clock.get_last_lr() == [lr], "Scheduler and optimizer differ")
            self.opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(self.net(x), torch.zeros_like(ids))
            need(torch.isfinite(loss).item(), "Nonfinite synthetic loss")
            loss.backward()
            self.opt.step()
            self.clock.step()
            steps.append(
                dict(
                    step=s,
                    lr=lr,
                    loss=loss.item(),
                    members=ids.tolist(),
                    input=digest(x),
                    **self.updates(),
                )
            )
            if interrupt and len(steps) == 1:
                interrupt(steps)
        need(
            [i for step in steps for i in step["members"]] == order,
            "Loading order differs from sample",
        )
        self.order = order
        return steps

    def validate(self, interrupt=None):
        sizes = self.meta["schedule"]["validation"]
        x = validation(sum(sizes))
        before = self.updates()
        rows: list[dict] = []
        self.net.eval()
        try:
            with torch.inference_mode():
                for batch in x.split(sizes):
                    start = len(rows)
                    keys = [f"probe/{i}" for i in range(start, start + len(batch))]
                    rows.extend(records(keys, self.net(batch)))
                    if interrupt and not start:
                        interrupt(rows)
                tail = x[-sizes[-1] :]
                padded = torch.cat([tail, tail[-1:].expand(sizes[0] - len(tail), -1)])
                cropped = records(keys, self.net(padded)[: len(tail)])
        finally:
            self.net.train()
        need(before == self.updates(), "Validation changed state")
        return dict(rows=rows, padded_tail=cropped)
