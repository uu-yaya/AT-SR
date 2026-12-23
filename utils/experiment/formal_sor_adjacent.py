"""表 61 的 w/o ITRC。取实验 2.1 的相邻候选，重新评价 BLCE 和 SCG。"""

from pathlib import Path
import argparse
import os

import numpy as np

from utils.io import need, now, read, save, sha
from . import formal_pad as pad, formal_sor as stage
from .inputs.build import fingerprint
from .pad_contract import checked_json
from .preflight_recognition_inputs import _adjacent_gate

TEST = "273cfb9cf8cb5aeed5c3ad354637f502d32f46605a6e74f5061de4f19158070e"


def basis(root, c, d):
    need(c in ("C5", "C6") and d in (1, 2, 3), "Outside w/o ITRC scope")
    key = stage.pairs.version_key(c, d)
    ref = checked_json(root / "test.index.json", TEST)["pins"][key]
    checked_json(root / "pins" / "test" / (key + ".json"), ref)
    folder, seal = stage.checked(root, "test", c, d)
    return (
        folder,
        seal,
        dict(
            source_sha256=ref,
            key=key,
            group=seal["group"],
            mode="Formal",
            method="w/o ITRC",
            reference="O0",
            gate="full",
            count=1337,
            implementation=sha(Path(__file__)),
            path_sha256=sha(
                Path(__file__).with_name("preflight_recognition_inputs.py")
            ),
        ),
    )


def predict(root, c, d):
    folder, seal, binding = basis(root, c, d)
    output = root / "adjacent" / binding["key"]
    output.mkdir(parents=True)
    writer = stage.Writer(output / "gated.bin")
    tokens = []
    items = stage.rows(folder / "decisions.bin", seal["files"]["decisions"], 1337)
    for row, item in zip(
        items, pad.iter_pad(root.parent / "pad", "test", c, d), strict=True
    ):
        z = item["B"]
        need(
            row["token"] == item["token"] and row["pad_sha256"] == pad.pad._pin(z),
            "Wrong PAD trace",
        )
        tokens.append(row["token"])
        alarm = stage.sor.full_alarm(z)
        b = _adjacent_gate(z, alarm)
        b["evidence_status"] = np.where(
            b["available"],
            np.where(b["used"].any(1), "finite", "no_evidence"),
            "no_candidate",
        )
        stage.sor_gates.check(z, alarm, b, "full", reference="O0")
        for k in ("idx", "source", "available", "candidate_xy", "ref_frames", "ref_xy"):
            need(
                np.array_equal(b[k], row["direct"]["O0"][k], equal_nan=True),
                f"Adjacent candidate changed: {k}",
            )
        writer.add(dict(token=row["token"], pad_sha256=row["pad_sha256"], **b))
    need(fingerprint(tokens) == binding["group"], "Wrong group order")
    f = output / "seal.json"
    save(f, dict(binding=binding, records=writer.seal(), time=now()))
    save(output / "pin.json", dict(sha256=sha(f)))
    print(now(), binding["key"], sha(f), flush=True)


def iter_adjacent(root, split, condition, draw):
    need(split == "test", "Only test w/o ITRC ablation")
    root = Path(root).resolve()
    _, _, binding = basis(root, condition, draw)
    output = root / "adjacent" / binding["key"]
    seal = checked_json(output / "seal.json", read(output / "pin.json")["sha256"])
    need(seal["binding"] == binding, "Wrong w/o ITRC identity")
    tokens = []
    for row in stage.rows(output / "gated.bin", seal["records"], 1337):
        tokens.append(row["token"])
        yield row
    need(fingerprint(tokens) == binding["group"], "Incorrect w/o ITRC group")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("condition", choices=["C5", "C6"])
    args = p.parse_args()
    for draw in (1, 2, 3):
        predict(args.root.resolve(), args.condition, draw)
