"""WS-41 原始含球 MP-GCN。preflight 不读样本，train 仅在明确授权后运行。"""

import argparse
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from mpgcn import model, scheduler
from mpgcn.dataset import Graph
from mpgcn.dataset.atsr_feeders.volleyball_weak import build_features
from mpgcn.model.MPGCN.blocks import Temporal_MultiScale_Block
from utils.io import bits, need, now, read, save, sha
from utils.readers.volleyball_inventory import EXPECTED, TEST, VALIDATION
from utils.readers.volleyball_roster import CLASSES
from ..archive import protect
from .model_support import (
    BATCH,
    CONFIG_SHA,
    EPOCHS,
    Inputs,
    STREAM_SHAPE,
    config,
    sources,
)


def preflight():
    cfg = config()
    args = cfg["dataset_args"]
    need(
        EXPECTED == {"train": (31, 2720), "validation": (8, 773), "test": (16, 1337)}
        and TEST.isdisjoint(VALIDATION)
        and args["part"] == "person"
        and args.get("window", [0, 41]) == [0, 41]
        and args.get("input_dims", 2) == 2
        and args["ball"]
        and args["inputs"] == "JVBM"
        and cfg["seed"] == 1
        and not cfg["pretrained_path"]
        and args["train_batch_size"] == args["eval_batch_size"] == BATCH
        and cfg["optimizer"] == "SGD"
        and cfg["lr_scheduler"] == "cosine"
        and cfg["scheduler_args"]["cosine"] == {"max_epoch": EPOCHS, "warm_up": 5},
        "Unexpected weak Volleyball setup",
    )
    return dict(
        schema="ws41.mpgcn.v1",
        config=CONFIG_SHA,
        classes=list(CLASSES),
        split={k: list(v) for k, v in EXPECTED.items()},
        shape=list(STREAM_SHAPE),
        seed=cfg["seed"],
        epochs=EPOCHS,
        batch=BATCH,
        train_steps=2720 // BATCH,
        validation_batches=[BATCH] * 48 + [5],
        select="max correct, earliest epoch",
        optimizer=cfg["optimizer_args"]["SGD"],
        cosine=cfg["scheduler_args"]["cosine"],
        model_args=cfg["model_args"],
        effective_temporal_dilations=[1, 2],
        test_opened=False,
    )


def network():
    cfg = config()
    graph = Graph(cfg["dataset"], **cfg["dataset_args"])
    need(
        len(graph.parts) == 12 and all(len(part) == 18 for part in graph.parts),
        "Expected the weak person partition",
    )
    # 原始配置 dilation 为单数，时间分支实参 dilations 仍取作者默认 [1, 2]。
    net = model.create(
        cfg["model_type"],
        data_shape=list(STREAM_SHAPE),
        num_class=8,
        A=torch.tensor(graph.A, dtype=torch.float32),
        parts=graph.parts,
        **cfg["model_args"],
    )
    blocks = [m for m in net.modules() if isinstance(m, Temporal_MultiScale_Block)]
    need(
        blocks
        and all(
            [b[-1].conv.dilation[0] for b in m.branches[:2]] == [1, 2] for m in blocks
        ),
        "Upstream temporal dilations changed",
    )
    return net


def best_epoch(correct):
    need(
        0 < len(correct) <= EPOCHS
        and all(
            type(x) is int and 0 <= x <= EXPECTED["validation"][1] for x in correct
        ),
        "Invalid validation count",
    )
    return correct.index(max(correct)) + 1


class _Clips(torch.utils.data.Dataset):
    """缓存原始 XY 与球坐标。训练时不做修复或屏蔽，第三通道不参与特征计算。"""

    def __init__(self, inputs, split, folder, resume):
        need(split in ("train", "validation"), "No test split in training")
        self.keys = inputs.keys[split]
        self.path = folder / (split + ".npy")
        shape = (len(self.keys), 41, 12 * 17 + 1, 2)
        if not resume:
            load = inputs.reader(split)
            data = np.lib.format.open_memmap(
                self.path, mode="w+", dtype=np.float64, shape=shape
            )
            for row, key in zip(data, self.keys, strict=True):
                xy, ball = load(key)
                row[:, :-1] = xy.reshape(41, -1, 2)
                row[:, -1] = ball
            data.flush()
            del data
        self.data = np.load(self.path, mmap_mode="r", allow_pickle=False)
        need(
            self.data.shape == shape and self.data.dtype == np.float64,
            "Bad coordinate cache",
        )
        self.labels = inputs.labels("train") if split == "train" else None

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        row = self.data[i]
        x = build_features(row[:, :-1].reshape(41, 12, 17, 2), row[:, -1])
        return x.astype(np.float32), i if self.labels is None else self.labels[i]


def _torch_save(path, obj):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            torch.save(obj, tmp)
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise
    Path(tmp.name).replace(path)


def _rng(device):
    state = np.random.get_state(legacy=False)
    state["state"]["key"] = state["state"]["key"].tolist()
    gpu = None
    if device.type == "cuda":
        gpu = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        gpu = torch.mps.get_rng_state()
    return dict(
        numpy=state, python=random.getstate(), cpu=torch.get_rng_state(), gpu=gpu
    )


def _load_checkpoint(folder, row):
    path = folder / f"epoch-{row['epoch']:02d}.pt"
    need(sha(path) == row["checkpoint_sha256"], "Checkpoint digest differs")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    need(
        ckpt["epoch"] == row["epoch"]
        and ckpt["validation"] == row["validation_sha256"]
        and ckpt["setup"] == row["setup"],
        "Checkpoint belongs to another epoch",
    )
    return ckpt


def _resume(state, net, opt, schedule, device):
    net.load_state_dict(state["model"], strict=True)
    opt.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["scheduler"])
    rng = state["rng"]
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])
    torch.set_rng_state(rng["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["gpu"], device)
    elif device.type == "mps":
        torch.mps.set_rng_state(rng["gpu"])


def _validation(path, digest):
    need(path.is_file() and sha(path) == digest, "Validation predictions changed")
    x = np.load(path, allow_pickle=False)
    need(
        x.dtype == np.float32
        and x.shape == (EXPECTED["validation"][1], 8)
        and np.isfinite(x).all(),
        "Invalid validation logits",
    )
    return x


def _history(folder, setup_hash, labels=None):
    rows = read(folder / "epochs.json")
    need(len(rows) <= EPOCHS, "Too many epochs")
    for epoch, row in enumerate(rows, 1):
        need(
            row["epoch"] == epoch
            and row["setup"] == setup_hash
            and row["updates"] == epoch * (EXPECTED["train"][1] // BATCH),
            "Epoch order, update count or setup changed",
        )
        scores = _validation(
            folder / f"validation-{epoch:02d}.npy", row["validation_sha256"]
        )
        if labels is not None:
            need(
                row["labels"] == bits(labels)
                and row["correct"] == np.count_nonzero(scores.argmax(1) == labels),
                "Validation class binding or count mismatch",
            )
    if rows:
        best_epoch([r["correct"] for r in rows])
    return rows


def _update(net, loader, opt, schedule, device):
    net.train()
    total = 0.0
    for x, y in loader:
        opt.zero_grad(set_to_none=True)
        logits, _ = net(x.to(device))
        loss = torch.nn.functional.cross_entropy(logits, y.to(device))
        need(torch.isfinite(loss).item(), "Nonfinite training loss")
        loss.backward()
        opt.step()
        schedule.step()
        total += loss.item()
    return total / len(loader)


@torch.inference_mode()
def _validate(net, loader, device, path):
    net.eval()
    chunks = []
    offset = 0
    for x, index in loader:
        need(
            torch.equal(index, torch.arange(offset, offset + len(x))),
            "Validation order",
        )
        logits, _ = net(x.to(device))
        chunks.append(logits.cpu().numpy())
        offset += len(x)
    np.save(path, np.concatenate(chunks), allow_pickle=False)
    digest = sha(path)
    return digest, _validation(path, digest)


def train(*, verification, output, device, authorize_train=False, resume=False):
    inputs = Inputs(verification, "train", authorize_train)
    folder = Path(output)
    protect(folder, Path(verification).parent)
    plan = preflight()
    device = torch.device(device)
    need(device.type in ("cpu", "cuda", "mps"), "Unexpected training device")
    if resume:
        need(
            folder.is_dir() and not (folder / "trained.json").exists(),
            "Resume requires an unfinished training directory",
        )
    else:
        folder.mkdir(parents=True, exist_ok=False)
    train_set = _Clips(inputs, "train", folder, resume)
    valid_set = _Clips(inputs, "validation", folder, resume)
    setup = dict(
        plan=plan,
        verification=inputs.stamp,
        sources=sources(),
        device=str(device),
        torch=str(torch.__version__),
        numpy=np.__version__,
        train_labels=bits(train_set.labels),
        train_sha256=sha(train_set.path),
        validation_sha256=sha(valid_set.path),
        keys=inputs.keys,
    )
    path = folder / "setup.json"
    if not resume:
        save(path, setup)
        save(folder / "epochs.json", [])
    need(
        read(path) == json.loads(json.dumps(setup)),
        "Incompatible training inputs or setup",
    )
    setup_hash = sha(path)
    random.seed(plan["seed"])
    np.random.seed(plan["seed"])
    torch.manual_seed(plan["seed"])
    net = network().to(device)
    loader = torch.utils.data.DataLoader(
        train_set, batch_size=BATCH, shuffle=True, drop_last=True
    )
    valid = torch.utils.data.DataLoader(
        valid_set, batch_size=BATCH, shuffle=False, drop_last=False
    )
    need(
        len(loader) * BATCH == len(train_set)
        and len(valid) == len(plan["validation_batches"]),
        "Wrong WS-41 batch coverage",
    )
    opt = torch.optim.SGD(net.parameters(), **plan["optimizer"])
    policy = scheduler.create("cosine", len(loader), **plan["cosine"])
    # 原实现余弦段返回 numpy.float64。归一到 Python float，检查点可安全只读加载。
    multiplier = policy.get_lambda()[1]
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: float(multiplier(step))
    )
    log = _history(folder, setup_hash)
    labels = None
    if log:
        labels = inputs.labels("validation")
        _history(folder, setup_hash, labels)
        for row in log[:-1]:
            need(
                sha(folder / f"epoch-{row['epoch']:02d}.pt")
                == row["checkpoint_sha256"],
                "Previous checkpoint changed",
            )
        _resume(_load_checkpoint(folder, log[-1]), net, opt, schedule, device)
        need(schedule.last_epoch == log[-1]["updates"], "Scheduler position mismatch")
    for epoch in range(len(log) + 1, EPOCHS + 1):
        loss = _update(net, loader, opt, schedule, device)
        digest, scores = _validate(
            net, valid, device, folder / f"validation-{epoch:02d}.npy"
        )
        # 预测完整落盘并回读后，才按固定名册关联验证集标签。
        if labels is None:
            labels = inputs.labels("validation")
        checkpoint = folder / f"epoch-{epoch:02d}.pt"
        _torch_save(
            checkpoint,
            dict(
                epoch=epoch,
                setup=setup_hash,
                validation=digest,
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=schedule.state_dict(),
                rng=_rng(device),
            ),
        )
        row = dict(
            epoch=epoch,
            updates=schedule.last_epoch,
            loss=loss,
            time=now(),
            setup=setup_hash,
            validation_sha256=digest,
            labels=bits(labels),
            correct=int(np.count_nonzero(scores.argmax(1) == labels)),
            checkpoint_sha256=sha(checkpoint),
        )
        log.append(row)
        save(folder / "epochs.json", log)
        print(json.dumps(row), flush=True)
    need(
        _history(folder, setup_hash, labels) == log
        and sha(path) == setup_hash
        and inputs.stamp == sha(verification)
        and setup["sources"] == sources()
        and setup["train_sha256"] == sha(train_set.path)
        and setup["validation_sha256"] == sha(valid_set.path),
        "Training artifacts changed",
    )
    winner = best_epoch([r["correct"] for r in log])
    _torch_save(folder / "model.pt", _load_checkpoint(folder, log[winner - 1])["model"])
    save(
        folder / "trained.json",
        dict(
            best_epoch=winner,
            model_sha256=sha(folder / "model.pt"),
            setup_sha256=setup_hash,
            verification=inputs.stamp,
            epochs_sha256=sha(folder / "epochs.json"),
        ),
    )
    return folder / "trained.json"


def selected(folder, stamp, device):
    """不读类别。复核每轮预测、最早最佳轮、检查点与导出的模型参数。"""
    folder = Path(folder)
    trained = read(folder / "trained.json")
    setup = read(folder / "setup.json")
    need(
        trained["verification"] == stamp == setup["verification"]
        and setup["plan"] == preflight()
        and setup["sources"] == sources()
        and trained["setup_sha256"] == sha(folder / "setup.json")
        and trained["epochs_sha256"] == sha(folder / "epochs.json")
        and trained["model_sha256"] == sha(folder / "model.pt"),
        "Training seal mismatch",
    )
    log = _history(folder, trained["setup_sha256"])
    need(
        len(log) == EPOCHS
        and trained["best_epoch"] == best_epoch([r["correct"] for r in log]),
        "Incomplete training or incorrect epoch selection",
    )
    state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    original = _load_checkpoint(folder, log[trained["best_epoch"] - 1])["model"]
    need(
        original.keys() == state.keys()
        and all(torch.equal(original[k], v) for k, v in state.items()),
        "Model differs from the selected checkpoint",
    )
    net = network()
    net.load_state_dict(state, strict=True)
    return net.to(device).eval(), trained["model_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("preflight")
    run = sub.add_parser("train", allow_abbrev=False)
    run.add_argument("--verification", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--device", required=True)
    run.add_argument("--authorize-train", action="store_true", required=True)
    run.add_argument("--resume", action="store_true")
    args = vars(parser.parse_args())
    if args.pop("action") == "preflight":
        print(json.dumps(preflight(), ensure_ascii=False))
    else:
        print(train(**args))


if __name__ == "__main__":
    main()
