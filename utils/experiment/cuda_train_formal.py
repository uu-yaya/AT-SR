"""P5 正式训练。每轮单独发布可核对的提交，恢复只从外部登记的最新完整提交开始。"""

import math
import os
import re
import shutil
from time import perf_counter
from uuid import uuid4

import torch

from utils.io import need, now, save, sha
from utils.readers.volleyball_roster import CLASSES
from . import cuda_train_core as core
from .inputs.build import fingerprint
from .mpgcn_fixed_validation import digest
from .mpgcn_verify import version
from .pad_contract import checked_bytes, checked_json, key
from .predict import mpgcn_direct as direct
from .scoring.mpgcn_validation import count, verify_rows

SCHEMA = "atsr.mpgcn.formal.cuda.v1"
FIRST_PERM = "350a12d85f377df5d7da2cbe33869023c68c5cc708a383a7ad7650d18022a726"


def store(path, data):
    save(path, data)
    return sha(path)


def metadata(args, runtime, run, train_keys, val_keys):
    need(re.fullmatch("[a-f0-9]{32}", run), "Invalid run")
    return dict(
        schema=SCHEMA,
        run=run,
        mode="Formal",
        runtime=runtime,
        gate_sha256=key(args.gate_sha256),
        manifest_sha256=key(args.manifest_sha256),
        code=version(
            "utils/experiment/cuda_train_formal.py",
            "utils/experiment/cuda_data.py",
            "utils/experiment/scoring/mpgcn_validation.py",
            "utils/experiment/inputs/build.py",
            "utils/experiment/inputs/manifests.py",
            "utils/experiment/pad_contract.py",
            "utils/io.py",
        ),
        train_keys=train_keys,
        validation_keys=val_keys,
        pretrained=False,
        criterion="earliest maximum correct/773",
        validation_padding="repeat last to 16, keep 5",
    )


def data(args):
    from .cuda_data import load_inputs

    keys, x, vkeys, vx = load_inputs(args.data, args.manifest_sha256)
    for split, members, tensor, n in (
        ("train", keys, x, 2720),
        ("validation", vkeys, vx, 773),
    ):
        need(
            len(members) == len(set(members)) == n
            and all(k.startswith(split + "/") for k in members)
            and tensor.shape == (n, *core.SHAPE)
            and tensor.dtype == torch.float32
            and tensor.device.type == "cpu"
            and tensor.is_contiguous(),
            f"Wrong {split} input",
        )
    return keys, x, vkeys, vx


def labels(args, split):
    from .cuda_data import load_labels

    result = load_labels(args.data, args.manifest_sha256, split)
    need(
        result.shape == (2720 if split == "train" else 773,)
        and result.dtype == torch.int64
        and result.device.type == "cpu"
        and result.min().item() >= 0
        and result.max().item() < 8,
        f"Invalid {split} labels",
    )
    return result


def train_epoch(engine, x, y, epoch, folder, report):
    start = perf_counter()
    order, loader = core.batches(2720, engine.sampler, engine.loader)
    need(
        sorted(order) == list(range(2720))
        and (epoch != 1 or fingerprint(order) == FIRST_PERM),
        "Wrong training permutation",
    )
    steps = []
    for i, ids in enumerate(loader):
        need(ids.tolist() == order[16 * i : 16 * i + 16], "Loader and sampler differ")
        step = 170 * (epoch - 1) + i
        event = engine.update(x[ids], y[ids], step)
        steps.append(dict(**event, indices=ids.tolist()))
        if i == 0 or (i + 1) % 20 == 0 or i == 169:
            progress = dict(
                epoch=epoch,
                batch=i + 1,
                completed_updates=step + 1,
                elapsed_seconds=perf_counter() - start,
                loss=event["loss"],
                lr=event["lr"],
            )
            save(folder / "progress.json", progress)
            report(stage="training", **progress)
    need(len(steps) == 170, "Incomplete training epoch")
    return dict(
        order_sha256=fingerprint(order), steps=steps, seconds=perf_counter() - start
    )


def verify_training(doc, header, order):
    need(
        doc["header"] == header
        and len(doc["steps"]) == 170
        and doc["order_sha256"] == fingerprint(order),
        "Wrong epoch or training order",
    )
    for i, event in enumerate(doc["steps"]):
        step = (header["epoch"] - 1) * 170 + i
        need(
            event["step"] == step
            and abs(event["lr"] - core.rate(step)) <= 1e-15
            and event["indices"] == order[16 * i : 16 * i + 16]
            and math.isfinite(event["loss"])
            and key(event["input_sha256"]),
            f"Invalid training event {step}",
        )


def seal(net, keys, x, header):
    rows = core.blind(net, keys, x)
    return dict(
        header=header,
        sizes=core.SIZES,
        physical_sizes=[16] * 49,
        rows=rows,
        padded_tail=rows[-5:],
    )


def check_predictions(doc, header, keys):
    need(
        doc.keys() == {"header", "sizes", "physical_sizes", "rows", "padded_tail"}
        and doc["header"] == header
        and doc["sizes"] == core.SIZES
        and doc["physical_sizes"] == [16] * 49,
        "Wrong validation origin or batch boundaries",
    )
    verify_rows(doc, {"sizes": core.SIZES, "classes": CLASSES}, keys)


def score(args, folder, pin, header, keys):
    doc = checked_json(folder / "validation.json", pin)
    check_predictions(doc, header, keys)
    truth = labels(args, "validation").tolist()
    return dict(
        header=header, validation_sha256=pin, **count(doc["rows"], truth, core.SIZES)
    )


def recount(doc, truth):
    """独立从原始分量选首个最高类，复算每批及混淆矩阵。"""
    matrix = [[0] * 8 for _ in range(8)]
    hits = []
    for row, label in zip(doc["rows"], truth, strict=True):
        best = max(range(8), key=row["scores"].__getitem__)
        matrix[label][best] += 1
        hits.append(int(best == label))
    return dict(
        correct=sum(hits),
        denominator=len(hits),
        matrix=matrix,
        batch_correct=[sum(hits[i : i + 16]) for i in range(0, len(hits), 16)],
        sizes=core.SIZES,
    )


def folder_for(out, name):
    need(type(name) is str and re.fullmatch("[a-f0-9]{32}", name), "Wrong epoch folder")
    folder = out / name
    need(folder.resolve() == folder, "Unexpected epoch location")
    return folder


def check_state(state, identity, epoch, summary):
    step = 170 * epoch
    need(
        state["identity"] == identity
        and state["step"] == step == state["scheduler"]["last_epoch"]
        and core.state_summary(state) == summary,
        "Incomplete or mismatched epoch state",
    )
    lr = state["optimizer"]["param_groups"][0]["lr"]
    need(
        state["scheduler"]["_last_lr"] == [lr] and abs(lr - core.rate(step)) <= 1e-15,
        "Invalid checkpoint schedule",
    )


def publish(out, folder, pointer, previous_pin):
    """最后一步替换 current.json。未被它引用的目录始终视作未提交。"""
    current = out / "current.json"
    if previous_pin:
        checked_json(current, previous_pin)
    else:
        need(not current.exists(), "Competing training run")
    commit = folder / "commit.json"
    pin = store(commit, pointer)
    raw = checked_bytes(commit, pin)
    for path in folder.iterdir():
        with path.open("rb") as f:
            os.fsync(f.fileno())
    pending = out / (folder.name + ".pending")
    with pending.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    pending.replace(current)
    checked_json(current, pin)
    return pin


def advance(args, engine, x, y, vkeys, vx, identity, prior, pin, attempt, report):
    out = args.out
    epoch = 1 if prior is None else prior["epoch"] + 1
    folder = folder_for(out, uuid4().hex)
    folder.mkdir()
    started = perf_counter()
    info = dict(epoch=epoch, attempt=attempt, previous=pin, folder=folder.name)
    save(folder / "started.json", dict(**info, time=now()))
    report(stage="epoch_started", **info)
    phase = "training"
    try:
        train = train_epoch(engine, x, y, epoch, folder, report)
        phase = "checkpoint"
        state = engine.snapshot(identity)
        summary = core.state_summary(state)
        header = dict(
            identity=identity, epoch=epoch, steps=170 * epoch, model=summary["model"]
        )
        training = store(folder / "train.json", dict(header=header, **train))
        checkpoint = core.save_state(folder / "latest.pt", state)
        check_state(
            core.load_state(folder / "latest.pt", checkpoint), identity, epoch, summary
        )
        phase = "validation"
        validation = store(
            folder / "validation.json", seal(engine.net, vkeys, vx, header)
        )
        need(
            core.state_summary(engine.snapshot(identity)) == summary,
            "Validation changed training state",
        )
        phase = "scoring"
        scored = score(args, folder, validation, header, vkeys)
        scoring = store(folder / "score.json", scored)
        correct = scored["correct"]
        phase = "best"
        if prior is None or correct > prior["best_correct"]:
            best_pin = core.save_state(folder / "best.pt", state["model"])
            need(
                digest(core.load_state(folder / "best.pt", best_pin))
                == summary["model"],
                "Wrong best",
            )
            best = dict(
                best_correct=correct,
                best_epoch=epoch,
                best_folder=folder.name,
                best_sha256=best_pin,
            )
        else:
            best = {k: v for k, v in prior.items() if k.startswith("best_")}
        phase = "commit"
        pointer = dict(
            info | header,
            **best,
            correct=correct,
            state=summary,
            training_sha256=training,
            validation_sha256=validation,
            scoring_sha256=scoring,
            checkpoint_sha256=checkpoint,
            previous_folder=prior["folder"] if prior else None,
            time=now(),
            seconds=perf_counter() - started,
            memory=core.memory(),
        )
        return pointer, publish(out, folder, pointer, pin)
    except BaseException as exc:
        save(
            folder / "failure.json",
            dict(
                **info, phase=phase, failed=now(), error=f"{type(exc).__name__}: {exc}"
            ),
        )
        raise


def chain(out, anchor, identity):
    current = checked_json(out / "current.json", anchor)
    n = current["epoch"]
    need(type(n) is int and 1 <= n <= 65, "Incomplete run")
    records = []
    slot, pin = current["folder"], anchor
    for epoch in range(n, 0, -1):
        folder = folder_for(out, slot)
        item = checked_json(folder / "commit.json", pin)
        need(
            item["identity"] == identity
            and item["folder"] == slot
            and item["epoch"] == epoch
            and item["steps"] == epoch * 170
            and item["state"]["model"] == item["model"],
            "Broken commit chain",
        )
        records.append(item)
        slot, pin = item["previous_folder"], item["previous"]
    need(slot is None and pin is None, "Wrong initial boundary")
    return records[::-1]


def audit(args, anchor, identity, vkeys, *, final):
    """先查提交链、抽样顺序、状态和每条预测，再仅在复评域关联标签。"""
    out = args.out
    commits = chain(out, anchor, identity)
    need(not final or len(commits) == 65, "Incomplete 65-epoch series")
    sampler = torch.Generator().manual_seed(core.SEED)
    loader = torch.Generator().manual_seed(core.SEED)
    for item in commits:
        epoch = item["epoch"]
        folder = folder_for(out, item["folder"])
        header = {k: item[k] for k in ("identity", "epoch", "steps", "model")}
        train = checked_json(folder / "train.json", item["training_sha256"])
        order, batches = core.batches(2720, sampler, loader)
        iter(batches)  # DataLoader 在建迭代器时消费独立的基种子。
        verify_training(train, header, order)
        state = core.load_state(folder / "latest.pt", item["checkpoint_sha256"])
        check_state(state, identity, epoch, item["state"])
        need(
            torch.equal(state["rng"]["sampler"], sampler.get_state())
            and torch.equal(state["rng"]["loader"], loader.get_state()),
            "Sampler or loader state mismatch",
        )
        doc = checked_json(folder / "validation.json", item["validation_sha256"])
        check_predictions(doc, header, vkeys)
        if item["best_epoch"] == epoch:
            best = core.load_state(folder / "best.pt", item["best_sha256"])
            need(digest(best) == item["model"], "Wrong historical best")
    truth = labels(args, "validation").tolist()
    winner = None
    counts = []
    for item in commits:
        folder = folder_for(out, item["folder"])
        pin = item["validation_sha256"]
        doc = checked_json(folder / "validation.json", pin)
        score = checked_json(folder / "score.json", item["scoring_sha256"])
        expected = dict(
            header=doc["header"], validation_sha256=pin, **recount(doc, truth)
        )
        need(
            fingerprint(score) == fingerprint(expected)
            and item["correct"] == expected["correct"],
            f"Incorrect ledger at epoch {item['epoch']}",
        )
        counts.append(item["correct"])
        if winner is None or item["correct"] > winner["correct"]:
            winner = item
        need(
            item["best_epoch"] == winner["epoch"]
            and item["best_correct"] == winner["correct"]
            and item["best_folder"] == winner["folder"]
            and item["best_sha256"] == winner["best_sha256"],
            "Incorrect best, ties must retain earliest epoch",
        )
    checked_json(out / "current.json", anchor)
    return commits[-1], winner, counts


def reload_chosen(out, chosen, keys, x):
    folder = folder_for(out, chosen["folder"])
    state = core.load_state(folder / "best.pt", chosen["best_sha256"])
    need(digest(state) == chosen["model"], "Chosen model mismatch")
    net = direct.initialize()
    net.load_state_dict(state, strict=True)
    net.to(core.DEVICE).eval().requires_grad_(False)
    need(digest(net.state_dict()) == chosen["model"], "Reloaded state differs")
    reference = checked_json(folder / "validation.json", chosen["validation_sha256"])
    actual = seal(net, keys, x, reference["header"])
    need(
        fingerprint(actual) == fingerprint(reference)
        and digest(net.state_dict()) == chosen["model"],
        "Selected weight did not exactly reproduce all 773 eight-class outputs",
    )


def freeze(args, meta, identity, anchor, vkeys, vx, report):
    out = args.out
    report(stage="review_started", current_sha256=anchor)
    _, winner, counts = audit(args, anchor, identity, vkeys, final=True)
    ties = [i + 1 for i, c in enumerate(counts) if c == max(counts)]
    need(winner["epoch"] == ties[0], "Incorrect selected epoch")
    reload_chosen(out, winner, vkeys, vx)
    runtime = meta["runtime"]
    evidence = dict(
        schema=SCHEMA,
        mode="Formal",
        run=meta["run"],
        runtime=runtime,
        contract=runtime["contract"],
        model="MPGCN",
        dtype="float32",
        model_sha256=winner["best_sha256"],
        epoch=winner["epoch"],
        correct=winner["correct"],
        denominator=773,
        ties=ties,
        run_sha256=identity,
        current_sha256=anchor,
        validation_sha256=winner["validation_sha256"],
        correct_by_epoch=counts,
        validation_events=65 * 773,
        total_updates=11050,
        strict_reload=True,
        exact_members=773,
        formal_eligible=True,
    )
    info = dict(**evidence, approval=fingerprint(evidence))
    inference = out / "inference"
    checked_json(out / "current.json", anchor)
    if not inference.exists():
        staged = out / ("inference-" + uuid4().hex)
        staged.mkdir()
        src = folder_for(out, winner["folder"]) / "best.pt"
        weights = staged / "model.pt"
        weights.write_bytes(checked_bytes(src, winner["best_sha256"]))
        save(staged / "identity.json", info)
        for p in staged.iterdir():
            p.chmod(0o400)
        need(sha(weights) == winner["best_sha256"], "Failed to copy selected model")
        staged.rename(inference)
    path = inference / "identity.json"
    pin = sha(path)
    need(
        checked_json(path, pin) == info
        and sha(inference / "model.pt") == info["model_sha256"],
        "Prior delivery does not match review",
    )
    report(
        stage="review_passed",
        identity_sha256=pin,
        identity=str(path),
        current_sha256=anchor,
        epoch=winner["epoch"],
        correct=winner["correct"],
        ties=ties,
    )


def execute(args, runtime, attempt, report):
    from .cuda_data import CONTRACT

    need(
        fingerprint(runtime["contract"]) == CONTRACT,
        "Execution graph, source or class order differs from the registered input contract",
    )
    out = args.out
    args.data = args.data.resolve()
    pin = args.resume_sha256
    if pin:
        prior = checked_json(out / "current.json", pin)
        identity = key(prior["identity"])
        meta = checked_json(out / "run.json", identity)
        run = meta["run"]
    else:
        need(args.mode == "train", "Missing review pin")
        prior, run = None, uuid4().hex
    keys, x, vkeys, vx = data(args)
    expected = metadata(args, runtime, run, keys, vkeys)
    if pin:
        need(
            fingerprint(meta) == fingerprint(expected),
            "Run, data, code or environment changed",
        )
    else:
        meta = expected
        identity = store(out / "run.json", meta)
    if args.mode == "review":
        return freeze(args, meta, identity, pin, vkeys, vx, report)
    need(prior is None or prior["epoch"] < 65, "Training complete, use review")
    engine = core.Engine()
    if pin:
        prior, _, _ = audit(args, pin, identity, vkeys, final=False)
        folder = folder_for(out, prior["folder"])
        state = core.load_state(folder / "latest.pt", prior["checkpoint_sha256"])
        engine.restore(state, identity, prior["steps"], prior["state"])
        checked_json(out / "current.json", pin)
        del state
    else:
        need(
            digest(dict(engine.net.named_parameters()))
            == checked_json(args.gate.absolute(), args.gate_sha256)[
                "initial_parameters"
            ],
            "Initial parameters differ from registered seed and author version",
        )
    y = labels(args, "train")
    completed = prior["epoch"] if prior else 0
    report(
        stage="training_ready",
        run=run,
        run_sha256=identity,
        completed_epochs=completed,
        current_sha256=pin,
        memory=core.memory(),
    )
    started = perf_counter()
    for epoch in range(completed + 1, 66):
        if pin:
            checked_json(out / "current.json", pin)
        need(
            shutil.disk_usage(out).free > 2**27,
            "Insufficient space for next complete epoch",
        )
        prior, pin = advance(
            args, engine, x, y, vkeys, vx, identity, prior, pin, attempt, report
        )
        mean = (perf_counter() - started) / (epoch - completed)
        report(
            stage="committed",
            epoch=epoch,
            steps=prior["steps"],
            correct=prior["correct"],
            best_epoch=prior["best_epoch"],
            best_correct=prior["best_correct"],
            current_sha256=pin,
            seconds=prior["seconds"],
            eta_training_seconds=(65 - epoch) * mean,
            memory=core.memory(),
        )
    del engine, y, x
    freeze(args, meta, identity, pin, vkeys, vx, report)
