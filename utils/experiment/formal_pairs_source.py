"""正式输入准备端。独立核对原始双路、片段键和 P0 冻结凭据。"""
import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import os
from tempfile import NamedTemporaryFile

import numpy as np
import yaml

from utils.io import need, now, read, sha
from utils.readers.anatomy import COCO
from utils.readers.registry import audit_factory
from utils.readers.volleyball_inventory import EXPECTED
from .inputs import b2, feasibility, weight_evidence
from .inputs.acceptance import compare
from .inputs.build import fingerprint
from .inputs.population import detail_arrays, offset_plan, population
from .inputs.manifests import content, original_id

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "config/datasets/volleyball_group.yaml"
MATRIX = ROOT / "config/volleyball/p0-batches.yaml"
B2_ID = "038a1dc678a017985345bec9f93b59a5c93e11f8eb9d1694c9fcfb12b939a1e5"
SPLITS = ("train", "validation", "test")


def freeze_file(path, write):
    """以同目录临时文件提交。若存在，只接受完全相同的内容。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
        digest = sha(f.name)
        try:
            os.link(f.name, path)
        except FileExistsError:
            need(not path.is_symlink() and sha(path) == digest, f"Existing file differs {path}")
    return digest


def freeze(path, payload):
    return freeze_file(path, lambda f: f.write(
        json.dumps(payload, sort_keys=True, ensure_ascii=False,
                   allow_nan=False, separators=(",", ":")).encode() + b"\n"))


def pinned(path, expected):
    data = path.read_bytes()
    need(not path.is_symlink() and sha256(data).hexdigest() == expected, f"Pin mismatch {path}")
    return json.loads(data)


def source(raw, splits):
    os.environ["ATSR_VOLLEYBALL_RAW"] = str(Path(raw).resolve(strict=True))
    cfg = yaml.safe_load(DATASET.read_bytes())
    cls = audit_factory(cfg["adapter"])
    cls.validate_config(cfg)
    src = cls(cfg, ROOT, ROOT, {"splits": list(splits)})
    need(not src.synthetic and src.root == Path(raw).resolve(), "Source mismatch")
    need(src.batch_config[1] == sha(MATRIX), "P0 matrix mismatch")
    return src


def annotation_keys(src, video, anchors):
    """仅取首列键及文件指纹。不解析、输出或登记群体/个体类别。"""
    key = f"videos/{video}/annotations.txt"
    path = src.root / key
    need(path.resolve().is_relative_to(src.root), key)
    blob = path.read_bytes()
    need(sha256(blob).hexdigest() == src.registry["hashes"][key], f"{video} annotation hash")
    keys = sorted(line.split(None, 1)[0] for line in blob.splitlines())
    need(keys == sorted(f"{a}.jpg".encode() for a in anchors), f"{video} frame keys")
    return dict(sha256=src.registry["hashes"][key], keys=fingerprint(anchors), count=len(keys))


def inventory(src):
    expected = {role: set() for role in ("joints", "volleyball_ball_annotation", "videos")}
    videos, labels = {}, {}
    for split in SPLITS:
        keys = [tuple(map(int, k.split("-"))) for k in src.registry["roster"][split]]
        ids = sorted({v for v, _ in keys})
        compare(split, (len(ids), len(keys)), EXPECTED[split])
        need(keys == sorted(set(keys)), f"{split} duplicated or unordered")
        for v in ids:
            need(v not in videos, f"Overlap {v}")
            videos[v] = split
            labels[v] = annotation_keys(src, v, [a for i, a in keys if i == v])
            expected["videos"].add(f"videos/{v}/annotations.txt")
        for v, a in keys:
            expected["joints"].add(f"joints/{v}/{a}.pickle")
            expected["volleyball_ball_annotation"].add(f"volleyball_ball_annotation/{v}/{a}.txt")
    need(set(videos) == set(range(55)), "Video membership mismatch")
    for role, suffix in zip(expected, ("*.pickle", "*.txt", "annotations.txt"), strict=True):
        files = {str(p.relative_to(src.root)) for p in (src.root / role).glob("*/" + suffix)}
        declared = {k for k in src.registry["hashes"] if k.startswith(role + "/")}
        need(files == declared == expected[role], f"Missing or extra files for {role}")
    return labels


def clip_for(src, split, name, audit=False):
    """按 F02 保留完整 41 帧球。仅供特征模块使用的 20 帧另取 [10:30]。"""
    v, a = map(int, name.split("-"))
    if audit:
        result = src.inspect(split, name)
        need(result["complete"] and not result["errors"] and result["ready"]["paired"]
             and all(result["alignment"].values()), f"{name} alignment {result['errors']}")
    files = src.exp.source_paths(name)
    for role in ("pose", "ball"):
        p = files[role]
        need(p.resolve().is_relative_to(src.root) and
             sha(p) == src.registry["hashes"][str(p.relative_to(src.root))], f"{name} {role}")
    c = src.exp.read(name)
    errors = {}
    valid = src.observation_mask(name, c.xy, errors)
    ball = np.loadtxt(files["ball"], dtype=np.int64, ndmin=2)
    need(not errors and ball.shape == (41, 2) and np.array_equal(c.ball, ball[10:30])
         and all(c.sources[k] == src.registry["hashes"][str(files[k].relative_to(src.root))]
                 and c.sources[k] == sha(files[k]) for k in ("pose", "ball")),
         f"{name} source drift")
    clip = replace(c, observed=valid, occupied=valid.any((0, 2)), ball=ball, joint_types=None)
    pop = (detail_arrays if audit and split != "test" else population)(clip.xy, valid, COCO)
    item = dict(name=name, split=split, video=v, anchor=a, source_id=original_id(src, split, v, clip),
                pose_sha256=c.sources["pose"], ball_sha256=c.sources["ball"],
                frames=c.frames.tolist(), ball_frames=[a - 20, a + 20],
                slots=valid.sum((0, 2)).tolist(), ball=content(ball),
                occupied=int(clip.occupied.sum()), observed=int(valid.sum()),
                scale=pop["scale"].tolist(), **offset_plan(pop["H"], pop["E"]))
    if audit:
        compare(name + " slots", item["slots"], result["slots"])
    return clip, pop, item


def collect(src, split):
    values, rows = {}, []
    for name in src.registry["roster"][split]:
        _, p, row = clip_for(src, split, name, audit=True)
        rows.append(row)
        if split != "test":
            bucket = values.setdefault(row["video"], [[] for _ in COCO])
            for j in range(len(COCO)):
                bucket[j].append(p["D"][..., j][p["estimate"][..., j]])
    return rows, {v: [np.sort(np.concatenate(a)) for a in joints] for v, joints in values.items()}


def audit(raw, validation_ref, out):
    src = source(raw, SPLITS)
    labels = inventory(src)
    version, proof, file = b2.verified(src, DATASET, validation_ref)
    chosen = pinned(file, proof["freeze"])["frozen"]
    need(chosen["level"] == "P99.9" and chosen["weights_id"] == B2_ID, "Unexpected B2")
    summary, checks = {}, {}
    for split in SPLITS:
        rows, values = collect(src, split)
        if split == "train":
            levels = weight_evidence.estimates(values)
            full = next(r for r in levels if r["level"] == chosen["level"])
            compare("P99.9 train", feasibility.choice(full, COCO), chosen)
            checks[split] = full
        if split == "validation":
            threshold = chosen["threshold"]
            counts = np.sum([[len(a) for a in joints] for joints in values.values()], 0).tolist()
            exceed = np.sum([[(a > threshold).sum() for a in joints] for joints in values.values()], 0).tolist()
            checks[split] = weight_evidence.rates(counts, exceed)
            compare("fixed threshold", [sum(counts), sum(exceed)], [2517904, 1480])
        summary[split] = dict(
            clips=len(rows), videos=sorted({r["video"] for r in rows}),
            roster=freeze(out / "source" / f"{split}.json", rows),
            **{k: sum(r[k] for r in rows) for k in ("observed", "occupied", "N", "e")})
        print(now(), split, summary[split], flush=True)
    digest = freeze(out / "source" / "b2.json", dict(version=version, proof=proof, checks=checks,
                                                     choice=chosen, validation_ref=str(validation_ref)))
    report = dict(schema="atsr.formal.source.v1", raw=str(src.root), registry=src.version,
                  adapter=src.code, numpy=np.__version__, dataset=sha(DATASET), matrix=sha(MATRIX),
                  code=sha(__file__), annotation_keys=labels, splits=summary, b2=digest,
                  annotation_fields=["frame_key"], synthetic=False)
    pin = freeze(out / "source" / "audit.json", report)
    freeze(out / "pins" / "audit.json", {"audit": pin})
    print(now(), "audit", pin, "B2", digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--validation-ref", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    opts = parser.parse_args()
    audit(opts.raw, opts.validation_ref, opts.out)
