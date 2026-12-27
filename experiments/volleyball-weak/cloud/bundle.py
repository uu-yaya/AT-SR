"""按冻结清单导出 WS-41 云端运行文件。训练与无标签预测使用两份独立归档。"""

import argparse
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tomllib

from utils.experiment.volleyball_weak import freeze
from utils.experiment.volleyball_weak.archive import ROOT, EXPERIMENT
from utils.io import need, sha, read
import data

TARGET = data.STAGE.parent / "release"
CLOUD = EXPERIMENT / "cloud"
LOCK = "cc243d662fbbd023f46c5671039f791861535f3fff996d304d7e163024c72a82"
BOOT = ("uv", "python311.tar.gz", "requirements.txt", "expected-linux.txt")


def write_tar(name, members):
    """逐文件读入并复算，禁止链接、非白名单文件与隐式目录递归。"""
    target = TARGET / (name + ".tar.gz")
    check = TARGET / (name + ".sha256")
    need(not target.exists() and not check.exists(), "Use a fresh release directory")
    tmp = target.with_suffix(".partial")
    with tarfile.open(tmp, "x:gz", format=tarfile.GNU_FORMAT, compresslevel=3) as out:
        for path, (src, digest) in sorted(members.items()):
            need(
                not Path(path).is_absolute()
                and ".." not in Path(path).parts
                and not src.is_symlink(),
                "Unsafe member",
            )
            b = src.read_bytes()
            need(hashlib.sha256(b).hexdigest() == digest, "Changed: " + path)
            info = tarfile.TarInfo(path)
            info.mode = 0o700 if path == "bootstrap/uv" else 0o600
            info.size = len(b)
            out.addfile(info, BytesIO(b))
    with tarfile.open(tmp, "r|gz") as test:
        seen = set()
        for f in test:
            need(
                f.isfile() and f.name in members and f.name not in seen,
                "Unexpected member",
            )
            with test.extractfile(f) as inp:
                need(
                    hashlib.sha256(inp.read()).hexdigest() == members[f.name][1], f.name
                )
            seen.add(f.name)
        need(seen == members.keys(), "Bad archive inventory")
    tmp.rename(target)
    checksum = sha(target)
    check.write_text(f"{checksum}  {target.name}\n")
    print(target.name, len(members), target.stat().st_size, checksum, flush=True)


def inputs():
    for phase, files in data.inventory(ROOT).items():
        write_tar(phase, {n: (data.STAGE / phase / n, h) for n, h in files.items()})


def linux(src):
    from packaging.utils import parse_sdist_filename, parse_wheel_filename

    need(
        sha(ROOT / "uv.lock") == LOCK == sha(src / "atsr-nba-a10/uv.lock"),
        "Changed dependency lock",
    )
    meta = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    expected = dict(
        x.split("==")
        for x in (src / "atsr-nba-a10/bootstrap/expected-linux.txt")
        .read_text()
        .splitlines()
    )
    dest = TARGET / "wheelhouse"
    dest.mkdir(exist_ok=False)
    seen = {}
    lines = []
    for p in sorted((src / "wheelhouse").iterdir()):
        need(p.is_file() and not p.is_symlink(), "Invalid Linux package")
        name, v, *_ = (
            parse_wheel_filename(p.name)
            if p.suffix == ".whl"
            else parse_sdist_filename(p.name)
        )
        need(name not in seen and expected[name] == str(v), "Version differs")
        seen[name] = str(v)
        (item,) = [
            row for row in meta if row["name"] == name and row["version"] == str(v)
        ]
        h = sha(p)
        need(
            any(
                x["hash"] == "sha256:" + h
                and x["url"].split("/")[-1] == p.name
                and x["size"] == p.stat().st_size
                for x in item.get("wheels", []) or [item["sdist"]]
            ),
            "Linux lock mismatch",
        )
        shutil.copyfile(p, dest / p.name)
        need(sha(dest / p.name) == h, "Copy error")
        lines.append(f"{h}  wheelhouse/{p.name}\n")
    need(seen == expected and len(lines) == 70, "Missing Linux distribution")
    (TARGET / "wheelhouse.sha256").write_text("".join(lines))
    print("Verified Linux wheels and source archives", len(lines))


def core(src):
    from utils.experiment.volleyball_weak.runner import recognition, protocol, training

    from mpgcn.dataset.atsr_feeders.volleyball import volleyball_graph

    volleyball_graph()  # 首次构造四路特征时才读取的官方图与图配置。
    cert = read(protocol.FROZEN)
    need(freeze.check(installed=True)["verification"] == data.STAMP, "Wrong protocol")
    for phase in ("train", "predict", "score"):
        protocol.require_frozen(protocol.FROZEN, phase)
    training.preflight()
    recognition.matrix.load()
    sources = dict(cert["sources"])
    for path, info in read(ROOT / freeze.UPSTREAM)["files"].items():
        sources["models/mpgcn/" + path] = info["installed_sha256"]
    for f in ("verification.json", "verification.sha256"):
        p = protocol.FROZEN.with_name(f)
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    for module in tuple(sys.modules.values()):
        f = getattr(module, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        if p.suffix != ".py" or not p.is_relative_to(ROOT):
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(("models/mpgcn/", "utils/", "atsr/")) and rel not in sources:
            need(
                subprocess.check_output(["git", "show", rev + ":" + rel], cwd=ROOT)
                == p.read_bytes(),
                "Unregistered change " + rel,
            )
            sources[rel] = sha(p)
    for f in ("effective_train_mps.yaml", "graph.json"):
        key = "atsr/resources/volleyball/" + f
        sources[key] = sha(ROOT / key)
    sources["uv.lock"] = LOCK
    for f in ("probe.py", "verify_results.py", "data.py", "run.sh", "process.py"):
        p = CLOUD / f
        sources[p.relative_to(ROOT).as_posix()] = sha(p)
    for n in sources:
        need(
            n.startswith(
                (
                    "atsr/",
                    "utils/",
                    "models/mpgcn/",
                    "config/volleyball-weak/",
                    "experiments/volleyball-weak/",
                    "docs/migration/",
                    "uv.lock",
                )
            )
            and "/workdir/" not in n,
            "Wrong release scope",
        )
    members = {n: (ROOT / n, h) for n, h in sources.items()}
    b = src / "atsr-nba-a10"
    checks = {
        n: h
        for h, n in (
            line.split("  ", 1)
            for line in (b / "files.sha256").read_text().splitlines()
        )
    }
    for f in BOOT:
        path = "bootstrap/" + f
        members[path] = (b / path, checks[path])
    release = {
        "schema": "ws41.a10.v1",
        "base": rev,
        "verification": data.STAMP,
        "files": {n: v[1] for n, v in members.items()},
        "archives": {
            n: sha(TARGET / n)
            for n in ("train.sha256", "predict.sha256", "wheelhouse.sha256")
        },
    }
    p = TARGET / "release.json"
    p.write_text(json.dumps(release, indent=2, sort_keys=True) + "\n")
    members["release.json"] = (p, sha(p))
    q = TARGET / "files.sha256"
    q.write_text("".join(f"{v[1]}  {n}\n" for n, v in sorted(members.items())))
    members["files.sha256"] = (q, sha(q))
    write_tar("core", members)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["linux", "data", "core"])
    parser.add_argument("--linux-source", type=Path)
    a = parser.parse_args()
    TARGET.mkdir(exist_ok=True, parents=True)
    if a.action == "data":
        inputs()
    else:
        need(a.linux_source and a.linux_source.is_dir(), "Missing Linux dependencies")
        (linux if a.action == "linux" else core)(a.linux_source)
