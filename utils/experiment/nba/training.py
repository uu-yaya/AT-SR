"""NBA 独立训练与验证。正式训练需要显式授权，预检只核对划分和配置。"""

import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
import yaml

from mpgcn import model, scheduler
from mpgcn.dataset.atsr_feeders.nba import build_features, nba_graph, STREAM_SHAPE
from mpgcn.reader.nba_reader import NBA_Reader, read_pose_tracking
from utils.io import bits, need, now, read, save, sha, verify_files

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data/raw/nba"
SPLIT = ROOT / "experiments/nba/workdir/nba-0.2-0.3-20261226/split"
SPLIT_ID = "d5feb0dddd013120227d72cbf6606035bc10d9ebc695537e040f5d5afcdbdb94"
CONFIG = ROOT / "config/nba/mpgcn.yaml"
READER = NBA_Reader(str(RAW), None)
CLASSES = tuple(sorted(READER.class2idx, key=READER.class2idx.get))
OBJECT_SIZE = 72 * 2 * 3
EPOCHS = 65
BATCH = 16
# Ordered native observations. These fingerprints come from the NBA-0.3
# statistics/native_hashes.csv and NBA OFMR native/index.csv respectively.
NATIVE_IDS = {
    "train": "9e5556234488ed208a70170c859a2e945513c5151675163f64fdc3322a2e8ef0",
    "validation": "90f9b9e09bec9650361c6003dd2d28fb80342c6bcbabf7d95eee10ce0cdac879",
}


def _manifest():
    path = SPLIT / "split.json"
    need(sha(path) == SPLIT_ID, "NBA split identity mismatch")
    return read(path)


def roster(split, *, authorize_test=False):
    """只打开指定名册。训练和验证不通过 NBA_Reader.gendata('eval') 读取。"""
    need(
        split in ("train", "validation") or (split == "test" and authorize_test is True),
        "NBA split unavailable or not authorized",
    )
    doc = _manifest()
    path = SPLIT / f"{split}_clips.csv"
    ids = SPLIT / f"{split}_video_ids"
    verify_files(SPLIT, {p.name: doc["manifest_sha256"][p.name] for p in (path, ids)})
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = tuple(row["sample_id"] for row in rows)
    games = ids.read_text().strip().rstrip(",").split(",")
    need(
        all(x["sample_id"] == x["video_id"] + "-" + x["clip_id"] for x in rows)
        and len(set(keys)) == len(keys) == doc["parts"][split]["clips"]
        and len(set(games)) == len(games) == doc["parts"][split]["video_ids"]
        and set(games) == {x["video_id"] for x in rows},
        "Invalid NBA roster",
    )
    return keys


@lru_cache(maxsize=3)
def _allowed(split, authorized):
    return frozenset(roster(split, authorize_test=authorized))


def native_clip(sample_id, *, split="validation", authorize_test=False):
    """从白名单读取原生人体、篮球、篮网。此入口不打开活动标签。"""
    need(sample_id in _allowed(split, authorize_test is True), "Sample outside NBA split")
    game, clip = sample_id.split("-")

    def frames(kind):
        folder = RAW / kind / game / clip
        return [read(folder / f"{i:06d}") for i in range(72)]

    pose, _ = read_pose_tracking(frames("joints"), T=72, M=12, V=17, C=3)
    objects = READER.read_object(frames("objects"))
    need(
        pose.shape == (72, 12, 17, 3)
        and objects.shape == (72, 2, 3)
        and np.isfinite(pose).all()
        and np.isfinite(objects).all(),
        "Invalid NBA sample",
    )
    return pose[..., :2], pose[..., 2], objects


def _annotations(keys):
    result = {}
    for game in sorted({k.split("-")[0] for k in keys}):
        for line in (RAW / "videos" / game / "annotations.txt").read_text().splitlines():
            clip, name = line.split()
            key = f"{game}-{clip}"
            need(key not in result and name in CLASSES, "Duplicate clip or invalid NBA class")
            result[key] = READER.class2idx[name]
    need(
        set(result) == set(keys) and set(result.values()) == set(range(9)),
        "Missing clip or NBA class",
    )
    return np.array([result[k] for k in keys], dtype=np.int64)


def preflight():
    doc = _manifest()
    verify_files(
        ROOT,
        {
            p: h
            for p, h in doc["native_source_sha256"].items()
            if p.startswith("models/mpgcn/") or p == "config/nba/mpgcn.yaml"
        },
    )
    cfg = yaml.safe_load(CONFIG.read_text())
    need(
        cfg["dataset_args"]["train_batch_size"] == cfg["dataset_args"]["eval_batch_size"] == BATCH
        and cfg["scheduler_args"]["cosine"]["max_epoch"] == EPOCHS,
        "NBA training schedule mismatch",
    )
    ids = {s: roster(s) for s in ("train", "validation")}
    games = {s: {x.split("-")[0] for x in seq} for s, seq in ids.items()}
    official = set((RAW / "train_video_ids").read_text().strip().rstrip(",").split(","))
    need(
        games["train"].isdisjoint(games["validation"])
        and games["train"] | games["validation"] == official
        and len(official) == 151,
        "NBA train and validation games overlap or are incomplete",
    )
    return dict(
        split_sha256=SPLIT_ID,
        config_sha256=sha(CONFIG),
        classes=list(CLASSES),
        ids={s: doc["parts"][s] for s in ids},
        validation_each_epoch=True,
        select="maximum validation correct, earliest tie",
        train_epochs=EPOCHS,
        batch=BATCH,
        seed=cfg["seed"],
        optimizer=cfg["optimizer_args"]["SGD"],
        cosine=cfg["scheduler_args"]["cosine"],
        native_ids=NATIVE_IDS,
        input_shape=list(STREAM_SHAPE),
        device_config=cfg["gpus"],
        steps_per_epoch=len(ids["train"]) // BATCH,
        test_opened=False,
    )


def network():
    cfg = yaml.safe_load(CONFIG.read_text())
    graph = nba_graph()
    return model.create(
        cfg["model_type"],
        data_shape=list(STREAM_SHAPE),
        num_class=9,
        A=torch.Tensor(graph.A),
        parts=graph.parts,
        **cfg["model_args"],
    )


def best_epoch(correct):
    need(
        len(correct) > 0 and all(type(v) is int and 0 <= v <= 1528 for v in correct),
        "Invalid validation count",
    )
    return correct.index(max(correct)) + 1


class _Clips(torch.utils.data.Dataset):
    """原始帧仅读取一次。按需从原生节点构建四路特征。"""

    def __init__(self, folder, split):
        need(split in ("train", "validation"), "Training accepts train/validation only")
        self.keys = roster(split)
        path = folder / f"{split}.npy"
        size = 72 * 12 * 17 * 3
        data = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float64, shape=(len(self.keys), size + OBJECT_SIZE)
        )
        digest = hashlib.sha256()
        for row, key in zip(data, self.keys, strict=True):
            xy, v, obj = native_clip(key, split=split)
            pose = row[:size].reshape(72, 12, 17, 3)
            pose[..., :2], pose[..., 2], row[size:] = xy, v, obj.ravel()
            arrays = (pose, obj) if split == "train" else (xy, v, obj)
            digest.update((key + ":" + ":".join(map(bits, arrays)) + "\n").encode())
        need(digest.hexdigest() == NATIVE_IDS[split], f"Native NBA {split} inputs changed")
        data.flush()
        self.data = np.load(path, mmap_mode="r")
        self.labels = _annotations(self.keys) if split == "train" else None

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        row = self.data[index]
        pose = row[:-OBJECT_SIZE].reshape(72, 12, 17, 3)
        result = build_features(pose[..., :2], pose[..., 2], row[-OBJECT_SIZE:].reshape(72, 2, 3))
        return result.astype(np.float32), index if self.labels is None else self.labels[index]


def _sources():
    files = [
        Path(__file__),
        ROOT / "models/mpgcn/dataset/atsr_feeders/nba.py",
        ROOT / "models/mpgcn/scheduler/lr_schedulers.py",
        *sorted((ROOT / "models/mpgcn/model/MPGCN").glob("*.py")),
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def train(*, output, device, authorize_train=False):
    need(authorize_train is True, "NBA training requires explicit authorization")
    plan = preflight()
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load(CONFIG.read_text())
    sources = _sources()
    save(
        folder / "setup.json",
        dict(
            time=now(),
            plan=plan,
            config=cfg,
            sources=sources,
            device=str(device),
            torch=str(torch.__version__),
        ),
    )
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    net = network().to(device)
    train_set = _Clips(folder, "train")
    valid_set = _Clips(folder, "validation")
    loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH, shuffle=True, drop_last=True)
    valid = torch.utils.data.DataLoader(valid_set, batch_size=BATCH, shuffle=False, drop_last=False)
    need(len(loader) * BATCH == len(train_set), "Training coverage incomplete")
    opt = torch.optim.SGD(net.parameters(), **cfg["optimizer_args"]["SGD"])
    policy = scheduler.create("cosine", len(loader), **cfg["scheduler_args"]["cosine"])
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, policy.get_lambda()[1])
    log = []
    targets = None
    for epoch in range(1, EPOCHS + 1):
        net.train()
        total_loss = 0.0
        for x, y in loader:
            opt.zero_grad()
            out, _ = net(x.to(device))
            loss = torch.nn.functional.cross_entropy(out, y.to(device))
            need(torch.isfinite(loss).item(), "Non-finite training loss")
            loss.backward()
            opt.step()
            schedule.step()
            total_loss += loss.item()
        net.eval()
        scores = []
        with torch.inference_mode():
            for x, _ in valid:
                scores.append(net(x.to(device))[0].cpu().numpy())
        values = np.concatenate(scores)
        need(
            values.shape == (len(valid_set), 9) and np.isfinite(values).all(),
            "Invalid validation scores",
        )
        path = folder / f"validation-{epoch:02}.npy"
        np.save(path, values)
        digest = sha(path)
        need(bits(np.load(path)) == bits(values), "Validation score seal mismatch")
        if targets is None:
            targets = _annotations(valid_set.keys)
        correct = int(np.count_nonzero(values.argmax(1) == targets))
        state_path = folder / f"epoch-{epoch:02}.pt"
        numpy_rng = np.random.get_state(legacy=False)
        numpy_rng["state"]["key"] = numpy_rng["state"]["key"].tolist()
        torch.save(
            dict(
                epoch=epoch,
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=schedule.state_dict(),
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                python_rng=random.getstate(),
                numpy_rng=numpy_rng,
            ),
            state_path,
        )
        row = dict(
            epoch=epoch,
            correct=correct,
            validation_sha256=digest,
            loss=total_loss / len(loader),
            checkpoint_sha256=sha(state_path),
            time=now(),
        )
        log.append(row)
        if best_epoch([r["correct"] for r in log]) == epoch:
            torch.save(net.state_dict(), folder / "model.pt")
            row["selected_model_sha256"] = sha(folder / "model.pt")
        save(folder / "epochs.json", log)
        print(json.dumps(row), flush=True)
    need(
        _sources() == sources and plan == preflight(), "NBA training inputs changed during training"
    )
    save(
        folder / "trained.json",
        dict(
            plan=plan,
            sources=sources,
            best_epoch=best_epoch([r["correct"] for r in log]),
            setup_sha256=sha(folder / "setup.json"),
            epochs_sha256=sha(folder / "epochs.json"),
            model_sha256=sha(folder / "model.pt"),
            train_labels=bits(train_set.labels),
            validation_labels=bits(targets),
            train_data=sha(folder / "train.npy"),
            validation_data=sha(folder / "validation.npy"),
        ),
    )


def _verify_validation(folder, log):
    """加载已选模型前逐轮复核验证输出，无需再次打开活动标签。"""
    for row in log:
        path = folder / f"validation-{row['epoch']:02}.npy"
        need(path.is_file() and sha(path) == row["validation_sha256"], "Validation seal changed")
        scores = np.load(path, allow_pickle=False)
        need(
            scores.shape == (1528, 9) and scores.dtype.kind == "f" and np.isfinite(scores).all(),
            "Invalid validation score tensor",
        )


def selected(folder, device):
    folder = Path(folder)
    rec = read(folder / "trained.json")
    need(
        rec["plan"] == preflight()
        and rec["sources"] == _sources()
        and rec["model_sha256"] == sha(folder / "model.pt")
        and rec["setup_sha256"] == sha(folder / "setup.json")
        and rec["epochs_sha256"] == sha(folder / "epochs.json"),
        "NBA training artifacts changed",
    )
    log = read(folder / "epochs.json")
    need(
        [r["epoch"] for r in log] == list(range(1, EPOCHS + 1))
        and best_epoch([r["correct"] for r in log]) == rec["best_epoch"]
        and log[rec["best_epoch"] - 1]["selected_model_sha256"] == rec["model_sha256"],
        "Incomplete training or wrong selected epoch",
    )
    _verify_validation(folder, log)
    net = network()
    net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    return net.to(device).eval(), rec["model_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight",))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    # 训练统一经包入口验封。此处只做无标签预检。
    report = dict(
        plan=preflight(),
        sources={
            **_sources(),
            "utils/experiment/nba/recognition.py": sha(
                Path(__file__).with_name("recognition.py")
            ),
        },
        time=now(),
        mode="Verify",
        training_started=False,
        activity_labels_opened=False,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "preflight.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
