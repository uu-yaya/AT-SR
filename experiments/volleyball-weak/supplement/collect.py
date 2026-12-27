"""仅在本机验证原封存和补测封存。显式启用评分后才读取测试活动标签。"""

import argparse
import csv
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from utils.io import bits, need, now, read, save, sha

p = import_module("experiments.volleyball-weak.supplement.predict")
scoring = import_module("experiments.volleyball-weak.supplement.score")
ORIGINAL = p.EXPERIMENT / "results/ws41-recognition-v1"
AUDIT = "acc1ed9544ffb1bbbf20bac7987061c5090575be5e2f8ae360040a99efcebfc2"


def checked_rows(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def crosscheck(folder):
    """共同的 81 个版本和 16 个配对须与原归档逐项一致。"""
    for name, key, total, common in (
        ("versions", ("condition", "draw", "method"), 111, 81),
        ("pairs", ("condition", "A", "B"), 26, 16),
    ):
        index = {
            tuple(row[k] for k in key): row for row in checked_rows(ORIGINAL, name)
        }
        rows = checked_rows(folder, name)
        found = set()
        need(len(rows) == total, f"Wrong {name} size")
        for row in rows:
            k = tuple(row[field] for field in key)
            if k not in index:
                continue
            for field in row.keys() - set(key):
                a, b = row[field], index[k][field]
                need(
                    a == b or (a and b and abs(float(a) - float(b)) < 1e-10),
                    f"Baseline mismatch: {k} {field}",
                )
            found.add(k)
        need(len(found) == common, f"Wrong overlap for {name}")


def collect(runs, predictions, seal_sha256, output, authorize_score):
    need(not output.exists() and not output.is_symlink(), "Choose a new archive")
    inputs = p.rec.Inputs(p.CERT, "score", authorize_score)
    keys = inputs.keys["test"]
    need(sha(ORIGINAL / "audit.json") == AUDIT, "Original audit mismatch")
    original = read(ORIGINAL / "audit.json")
    need(sha(predictions / "seal.json") == seal_sha256, "Return hash mismatch")
    _, base, hashes = p.baseline(runs, inputs, "cpu")
    new, equal, changed = p.verify(predictions, keys, base, hashes)
    seed = p.matrix.load()[0]["bootstrap_seed"]
    need(
        sha(predictions / "seal.json") == seal_sha256
        and sha(p.CERT) == p.STAMP
        and not set(base).intersection(new)
        and bits(p.rec._clusters(keys, seed)[1])
        == original["bootstrap_weights_sha256"],
        "Invalid prediction or resampling identity",
    )
    # 标签仅在上面两批预测均通过完整性核验后才可读取。
    truth = inputs.labels("test")
    videos = np.array([int(k.split("-")[0]) for k in keys])
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / output.name
        folder.mkdir()
        scoring.score(folder, base | new, truth, videos)
        crosscheck(folder)
        audit = dict(
            schema="ws41.supplement.archive.v1",
            time=now(),
            status="post_hoc_supplement",
            verification=p.STAMP,
            model_sha256=p.MODEL,
            original_seal_sha256=p.BASE,
            original_archive_audit_sha256=AUDIT,
            supplement_seal_sha256=seal_sha256,
            device="NVIDIA A10",
            epochs=original["training"]["epochs"],
            selected_epoch=original["training"]["best_epoch"],
            sources={
                Path(f).name: sha(f) for f in (p.__file__, scoring.__file__, __file__)
            },
            clips=len(keys),
            videos=len(np.unique(videos)),
            test_labels_sha256=bits(truth),
            new_predictions=len(new) * len(keys),
            matched_existing_versions=81,
            matched_existing_comparisons=16,
            bootstrap_seed=seed,
            bootstrap_draws=10000,
            bootstrap_weights_sha256=original["bootstrap_weights_sha256"],
            draw_seeds=original["draw_seeds"],
            feature_tolerance=p.rec.TOL,
            new_versions=[
                dict(
                    condition=c,
                    draw=d,
                    method=m,
                    reference=p.FULL,
                    equal_inputs=int(equal[j].sum()),
                    changed_features=int(changed[j].sum()),
                )
                for j, (c, d, m) in enumerate(p.ADDED)
            ],
        )
        save(folder / "audit.json", audit)
        lines = [f"{sha(x)}  {x.name}\n" for x in sorted(folder.iterdir())]
        (folder / "SHA256SUMS").write_text("".join(lines))
        need(not output.exists(), "Output appeared while scoring")
        folder.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("runs", "predictions", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seal-sha256", required=True)
    parser.add_argument("--authorize-score", action="store_true", required=True)
    collect(**vars(parser.parse_args()))
