"""P5 独立复核。只接收 T4 的已完成提交、匿名验证输出与唯一获选模型。"""

import argparse
import json
import os
from pathlib import Path
import re
import tarfile
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import torch

from utils.io import now, need, save, sha
from . import cuda_train_core as core
from . import cuda_train_formal as cloud
from .cuda_train import check_gate
from .cuda_data import CONTRACT
from .inputs.build import fingerprint
from .mpgcn_fixed_validation import digest
from .mpgcn_verify import ROOT, config
from .pad_contract import checked_json, key

GATE = "50e0db276011034d42720f68aa3ff95f598e8c8a5aff2b9f7f43b49375c9d942"
MANIFEST = "e080eeac9824fc964556047c804242ccb84f13bf13474740c8bccba84f60329c"
RELEASE = "72598beae2a8604f5134556ce575786eb1869dbfdc5cbfe0057927e444f063f5"
JOB = "atsr-run01-t4"
REAL = JOB + "/formal01"
SYN = "atsr-syn02-t4/gate02/gate.json"
FORMAT = re.compile(
    r"atsr-syn0[12]-t4/synthetic\.log|"
    + SYN.replace(".", "\\.")
    + r"|atsr-run01-t4/(?:train\.log|FILES\.sha256|job\.sh|formal01/(?:run\.json|current\.json|inference/(?:identity\.json|model\.pt)|[a-f0-9]{32}/(?:commit|validation|score|train)\.json))"
)


def unpack(package, digest, dest):
    need(
        package.resolve() == package
        and not dest.exists()
        and sha(package) == key(digest),
        "Unknown T4 transfer",
    )
    staging = dest.with_name("import-" + uuid4().hex)
    staging.mkdir(mode=0o700)
    size = 0
    with tarfile.open(package, "r:gz") as archive:
        for item in archive:
            name = item.name.removeprefix("./")
            size += item.size
            need(
                item.isfile()
                and FORMAT.fullmatch(name)
                and 0 <= item.size <= 128 * 2**20
                and size < 512 * 2**20,
                "Unexpected item",
            )
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                raw = archive.extractfile(item).read()
                need(len(raw) == item.size, "Truncated file")
                f.write(raw)
            path.chmod(0o400)
    need(
        sha(package) == digest
        and (staging / REAL / "inference/identity.json").is_file(),
        "Package changed or incomplete",
    )
    staging.rename(dest)


def verify_archive(package, digest, folder):
    """包括上一次导入后尚未复核完成的目录。逐成员确认源包一致。"""
    need(sha(package) == key(digest) and not folder.is_symlink(), "Transfer mismatch")
    names = set()
    total = 0
    with tarfile.open(package, "r:gz") as archive:
        for item in archive:
            name = item.name.removeprefix("./")
            f = folder / name
            total += item.size
            need(
                item.isfile()
                and FORMAT.fullmatch(name)
                and name not in names
                and f.resolve() == f
                and f.is_file()
                and 0 <= item.size == f.stat().st_size <= 128 * 2**20
                and total < 512 * 2**20
                and archive.extractfile(item).read() == f.read_bytes(),
                "T4 entry and archive differ",
            )
            names.add(name)
    need(
        names
        == {
            f.relative_to(folder).as_posix()
            for f in folder.rglob("*")
            if not f.is_dir()
        }
        and sha(package) == digest,
        "T4 archive inventory changed",
    )


def setup(x):
    return SimpleNamespace(
        data=x / "train-input/bundle", manifest_sha256=MANIFEST, gate_sha256=GATE
    )


def check_registration(x, folder, info):
    src = x / "atsr-release01-t4.tar.gz"
    need(sha(src) == RELEASE, "Local release mismatch")
    with tarfile.open(src) as f:
        for k in ("FILES.sha256", "job.sh"):
            need(
                f.extractfile(k).read() == (folder / JOB / k).read_bytes(),
                "Cloud release mismatch",
            )
    runtime = info["runtime"]
    gate = checked_json(folder / SYN, GATE)
    check_gate(gate, runtime)
    need(
        fingerprint(runtime["contract"]) == CONTRACT == fingerprint(core.contract())
        and fingerprint(runtime["config"]) == fingerprint(config())
        and runtime["schedule"] == core.plan()
        and runtime["deterministic"] is True
        and runtime["precision"] == "float32"
        and not runtime["tf32"]
        and not runtime["amp"]
        and runtime["device"] in ["Tesla T4", "NVIDIA T4"]
        and runtime["capability"] == [7, 5]
        and runtime["config"]["seed"] == 1
        and runtime["workers"] == 0,
        "Training settings changed",
    )
    for p, h in runtime["code"]["files"].items():
        need(sha(ROOT / p) == h, f"Code mismatch {p}")
    return gate


def validate_selection(commits, counts):
    need(len(commits) == len(counts) == 65, "Incomplete selection")
    for n, r in enumerate(commits, 1):
        best = counts.index(max(counts[:n]))
        need(
            r["epoch"] == n
            and r["correct"] == counts[n - 1]
            and r["best_epoch"] == best + 1
            and r["best_correct"] == counts[best]
            and r["best_folder"] == commits[best]["folder"]
            and r["best_sha256"] == commits[best]["best_sha256"],
            "Inconsistent earliest selection",
        )
    return [i for i, v in enumerate(counts, 1) if v == max(counts)]


def prove_series(out, info, args):
    anchor = info["current_sha256"]
    run = info["run_sha256"]
    meta = checked_json(out / "run.json", run)
    train_keys, train_x, val_keys, _ = cloud.data(args)
    need(
        fingerprint(meta)
        == fingerprint(
            cloud.metadata(args, info["runtime"], info["run"], train_keys, val_keys)
        ),
        "Unexpected registration",
    )
    commits = cloud.chain(out, anchor, run)
    need(len(commits) == 65, "Missing commits")
    sampler = torch.Generator().manual_seed(1)
    validation = []
    stats = []
    for c in commits:
        i = c["epoch"]
        p = out / c["folder"]
        header = {k: c[k] for k in ("identity", "epoch", "steps", "model")}
        t = checked_json(p / "train.json", c["training_sha256"])
        order = torch.randperm(2720, generator=sampler).tolist()
        need(
            sorted(order) == list(range(2720))
            and (i != 1 or fingerprint(order) == cloud.FIRST_PERM),
            "Invalid training order",
        )
        cloud.verify_training(t, header, order)
        for event in t["steps"]:
            need(
                digest(train_x[event["indices"]]) == event["input_sha256"],
                "Wrong actual batch values",
            )
        v = checked_json(p / "validation.json", c["validation_sha256"])
        cloud.check_predictions(v, header, val_keys)
        validation.append(v)
        stats.append(
            dict(
                epoch=i,
                updates=170 * i,
                mean_loss=float(np.mean([e["loss"] for e in t["steps"]])),
                first_lr=t["steps"][0]["lr"],
                last_lr=t["steps"][-1]["lr"],
                elapsed=c["seconds"],
                gpu=c["memory"],
                training_seconds=t["seconds"],
            )
        )
    # 只在全部验证预测通过验封后关联验证标签。
    labels = cloud.labels(args, "validation").numpy()
    need(set(labels) == set(range(8)), "Unrepresented class in validation")
    counts = []
    for c, v, z in zip(commits, validation, stats, strict=True):
        p = out / c["folder"]
        s = checked_json(p / "score.json", c["scoring_sha256"])
        actual = np.argmax([r["scores"] for r in v["rows"]], axis=1)
        hits = actual == labels
        matrix = np.bincount(labels * 8 + actual, minlength=64).reshape(8, 8)
        count = int(hits.sum())
        need(
            s
            == dict(
                header=v["header"],
                validation_sha256=c["validation_sha256"],
                correct=count,
                denominator=773,
                matrix=matrix.tolist(),
                sizes=[16] * 48 + [5],
                batch_correct=[int(hits[j : j + 16].sum()) for j in range(0, 773, 16)],
            ),
            "Incorrect validation event",
        )
        z.update(correct=count, denominator=773)
        counts.append(count)
    ties = validate_selection(commits, counts)
    chosen = commits[ties[0] - 1]
    expected = dict(
        schema=cloud.SCHEMA,
        mode="Formal",
        run=meta["run"],
        runtime=meta["runtime"],
        contract=meta["runtime"]["contract"],
        model="MPGCN",
        dtype="float32",
        model_sha256=chosen["best_sha256"],
        epoch=ties[0],
        correct=max(counts),
        denominator=773,
        ties=ties,
        run_sha256=run,
        current_sha256=anchor,
        validation_sha256=chosen["validation_sha256"],
        correct_by_epoch=counts,
        validation_events=50245,
        total_updates=11050,
        strict_reload=True,
        exact_members=773,
        formal_eligible=True,
    )
    need(
        info == dict(expected, approval=fingerprint(expected)),
        "Final transfer does not represent chosen snapshot",
    )
    weights = core.load_state(out / "inference/model.pt", info["model_sha256"])
    need(digest(weights) == chosen["model"], "Incorrect parameter/buffer digest")
    return stats, chosen


def validate(x, identity, archive):
    folder = x / "t4"
    out = folder / REAL
    info = checked_json(out / "inference/identity.json", identity)
    gate = check_registration(x, folder, info)
    events = [
        json.loads(line)
        for line in (folder / JOB / "train.log").read_text().splitlines()
        if line.startswith('{"time"')
    ]
    done = [e for e in events if e.get("stage") == "review_passed"]
    need(
        len(done) == 1
        and done[0]["identity_sha256"] == identity
        and done[0]["current_sha256"] == info["current_sha256"],
        "Absent cloud review",
    )
    stats, chosen = prove_series(out, info, setup(x))
    return dict(
        timestamp=now(),
        verified_by=sha(Path(__file__)),
        archive_sha256=archive,
        gate_sha256=GATE,
        release_sha256=RELEASE,
        inputs_sha256=MANIFEST,
        train_log_sha256=sha(folder / JOB / "train.log"),
        gate_memory=gate["memory"],
        epoch_stats=stats,
        identity_sha256=identity,
        epoch=chosen["epoch"],
        ties=info["ties"],
        correct=chosen["correct"],
        denominator=773,
        model_state=chosen["model"],
        model_sha256=chosen["best_sha256"],
        fold=chosen["folder"],
        verification="65 ordered epochs, 11050 observed training batches and 50245 validation outputs. Per-epoch optimizer, RNG and full checkpoints retained and verified on T4.",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("sha256")
    p.add_argument("identity")
    a = p.parse_args()
    x = a.base.resolve()
    os.umask(0o077)
    torch.set_num_threads(1)
    need(sha(a.archive) == key(a.sha256), "Wrong transferred bytes")
    if not (x / "t4").exists():
        unpack(a.archive.resolve(), a.sha256, x / "t4")
    verify_archive(a.archive.resolve(), a.sha256, x / "t4")
    doc = validate(x, key(a.identity), a.sha256)
    target = x / "p5-audit.json"
    if target.exists():
        old = json.loads(target.read_bytes())
        need(old == dict(doc, timestamp=old["timestamp"]), "Prior review changed")
    else:
        save(target, doc)
        target.chmod(0o400)
    print(
        "P5 audit",
        sha(target),
        doc["epoch"],
        doc["correct"],
        doc["ties"],
        doc["model_sha256"],
    )


if __name__ == "__main__":
    main()
