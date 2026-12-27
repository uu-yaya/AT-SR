"""WS-41 单卡合成准入。CPU 只做轻量自检，不能用于通过 CUDA 准入。"""

import argparse
import json
import math
from pathlib import Path
import platform
import random
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from utils.experiment.volleyball_weak import freeze
from utils.experiment.volleyball_weak.runner import training as tr
from utils.io import bits, need, now, read, save, sha


def machine(device):
    host = dict(
        system=platform.system(),
        arch=platform.machine(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    if device == "cpu":
        return host
    need(
        device == "cuda"
        and host["system"] == "Linux"
        and host["arch"] == "x86_64"
        and host["python"] == "3.11.9"
        and host["torch"].split("+")[0] == "2.11.0"
        and host["numpy"] == "1.26.4"
        and torch.version.cuda == "13.0",
        "Expected Linux x86_64, CPython 3.11.9, torch 2.11.0 cu130, NumPy 1.26.4",
    )
    need(
        torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "One CUDA device required",
    )
    info = torch.cuda.get_device_properties(0)
    need(
        "A10" in info.name.split()
        and (info.major, info.minor) == (8, 6)
        and info.total_memory > 20 * 1024**3,
        "Expected an NVIDIA A10 24 GB",
    )
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
        text=True,
        timeout=15,
    ).strip()
    need(smi.startswith("GPU-") and len(smi.splitlines()) == 1, "GPU identity")
    return dict(
        **host,
        device=info.name,
        memory=info.total_memory,
        gpu_driver=smi,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
    )


def identity(device):
    info = freeze.check(installed=True)
    plan = tr.preflight()
    need(
        info["verification"]
        == "6801a2db6758a7016c95d84c6afe5dca20b2f92bb60832489480600fea9554ee"
        and plan == read(freeze.ROOT / freeze.FOLDER / "protocol.json")["training"]
        and plan["batch"] == 16
        and plan["validation_batches"][-1] == 5,
        "Unexpected WS-41 training protocol",
    )
    return dict(
        schema="ws41.synthetic.v1",
        verification=info["verification"],
        sources=tr.sources(),
        implementation=sha(__file__),
        host=machine(device),
        device=device,
        plan=plan,
        batch=tr.BATCH if device == "cuda" else 2,
        validation=[16, 5] if device == "cuda" else [5],
        labels=False,
        training=False,
        test=False,
    )


def _setup(plan, device):
    net = tr.network().to(device)
    opt = torch.optim.SGD(net.parameters(), **plan["optimizer"])
    policy = tr.scheduler.create("cosine", plan["train_steps"], **plan["cosine"])
    multiplier = policy.get_lambda()[1]
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(multiplier(s)))
    return net, opt, schedule


def _inputs(size):
    # 使用原四路特征生成器，人体和球的位置都来自合成坐标。
    features = [
        tr.build_features(
            np.random.uniform(5, 500, size=(41, 12, 17, 2)),
            np.random.uniform(5, 500, size=(41, 2)),
        )
        for _ in range(size)
    ]
    x = torch.from_numpy(np.asarray(features, dtype=np.float32))
    need(tuple(x.shape) == (size, *tr.STREAM_SHAPE), "Invalid synthetic inputs")
    return x


@torch.inference_mode()
def _validation(net, x, batches, device):
    out = []
    net.eval()
    for part in x.split(batches):
        y = net(part.to(device))[0]
        need(
            tuple(y.shape) == (len(part), 8)
            and y.dtype == torch.float32
            and torch.isfinite(y).all().item(),
            "Invalid synthetic validation logits",
        )
        out.append(y.cpu())
    return torch.cat(out)


def _draw(device):
    # 抽查续训后下一批的打乱顺序，以及 Python、NumPy 与设备随机流。
    order = next(
        iter(torch.utils.data.DataLoader(range(2720), batch_size=16, shuffle=True))
    )
    return (
        random.random(),
        np.random.uniform(),
        order,
        torch.rand(16, device=device).cpu(),
    )


def exercise(spec, folder):
    device = torch.device(spec["device"])
    plan = spec["plan"]
    random.seed(plan["seed"])
    np.random.seed(plan["seed"])
    torch.manual_seed(plan["seed"])
    size = spec["batch"]
    x = _inputs(size + sum(spec["validation"]))
    train = [(x[:size], torch.arange(size) % 8)]
    net, opt, sched = _setup(plan, device)
    loss = tr._update(net, train, opt, sched, device)
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    need(
        grads
        and torch.stack([torch.isfinite(g).all() for g in grads]).all().item()
        and sched.last_epoch == 1
        and opt.param_groups[0]["lr"] > 0,
        "Invalid gradients or warm-up position",
    )
    scores = _validation(net, x[size:], spec["validation"], device)
    digest = bits(scores.numpy())
    checkpoint = folder / "epoch-01.pt"
    tr._torch_save(
        checkpoint,
        dict(
            epoch=1,
            setup="synthetic",
            validation=digest,
            model=net.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),
            rng=tr._rng(device),
        ),
    )
    row = dict(
        epoch=1,
        setup="synthetic",
        validation_sha256=digest,
        checkpoint_sha256=sha(checkpoint),
    )
    expected = _draw(device)
    state = tr._load_checkpoint(folder, row)
    restored, opt2, sched2 = _setup(plan, device)
    tr._resume(state, restored, opt2, sched2, device)
    torch.testing.assert_close(_draw(device), expected, rtol=0, atol=0)
    torch.testing.assert_close(opt2.state_dict(), opt.state_dict(), rtol=0, atol=0)
    need(sched.state_dict() == sched2.state_dict(), "Restored scheduler differs")
    replay = _validation(restored, x[size:], spec["validation"], device)
    torch.testing.assert_close(scores, replay, rtol=1e-5, atol=1e-6)
    # 首次预热步学习率为零。实际恢复后再执行下一步，核验参数确实更新。
    before = restored.fcn.weight.detach().clone()
    del grads, net, opt, sched, state
    loss2 = tr._update(restored, train, opt2, sched2, device)
    need(
        sched2.last_epoch == 2
        and not torch.equal(before, restored.fcn.weight)
        and torch.stack([torch.isfinite(p).all() for p in restored.parameters()])
        .all()
        .item(),
        "No valid update after restoring checkpoint",
    )
    return dict(
        losses=[loss, loss2],
        updates=sched2.last_epoch,
        validation_shape=list(scores.shape),
        max_reload_difference=(scores - replay).abs().max().item(),
        rng_replayed=True,
    )


def verify(report, spec):
    need(
        all(report.get(k) == v for k, v in spec.items())
        and report["status"] == "synthetic_pass"
        and report["updates"] == 2
        and report["rng_replayed"] is True
        and report["validation_shape"] == [sum(spec["validation"]), 8]
        and len(report["losses"]) == 2
        and all(math.isfinite(v) for v in report["losses"])
        and math.isfinite(report["max_reload_difference"])
        and (
            0 < report["peak_bytes"] <= spec["host"]["memory"]
            if spec["device"] == "cuda"
            else report["peak_bytes"] == 0
        ),
        "Synthetic admission mismatch",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, default=Path("runs/probe.json"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    spec = identity(args.device)
    if args.check:
        verify(read(args.output), spec)
        print("WS-41 synthetic probe verified", args.device)
        return
    need(not args.output.exists(), "Probe already exists. Verify with --check.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        results = exercise(spec, Path(tmp))
    peak = torch.cuda.max_memory_allocated() if args.device == "cuda" else 0
    report = dict(
        **spec,
        **results,
        peak_bytes=peak,
        time=now(),
        seconds=time.monotonic() - start,
        status="synthetic_pass",
    )
    verify(report, spec)
    save(args.output, report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
