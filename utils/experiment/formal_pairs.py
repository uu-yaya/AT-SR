"""正式配对输入接口。预测端只读取 public，评分端在封存后单独读取 truth。"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json

import numpy as np

from utils.io import need, read

SIZES = dict(validation=773, test=1337)
PUBLIC = {"token", "xy", "observed", "occupied", "frames", "persons", "anchor", "ball", "ball_frames"}
TRUTH = {"token", "video", "anchor", "reference", "reference_observed", "missing", "offset",
         "direction", "scale"}
BATCH = 12


def versions(split):
    """仅 validation 末尾三项为额外 C14 专项，不计入定量验证的 10 份。"""
    need(split in SIZES, "Expected validation or test")
    numbers = [0, 3, 4, 5, 14] if split == "validation" else range(15)
    return [(f"C{n}", d) for n in numbers for d in ((1, 2, 3) if n else (None,))]


def version_key(c, draw):
    return c if draw is None else f"{c}-{draw}"


def load_arrays(file, digest, fields):
    data = file.read_bytes()
    need(not file.is_symlink() and sha256(data).hexdigest() == digest, f"Damaged batch {file}")
    with np.load(BytesIO(data), allow_pickle=False) as a:
        need(set(a.files) == fields and len(a.files) == len(fields), f"Unexpected fields {file}")
        return {k: a[k] for k in a.files}


def _iterate(root, split, c, draw, role):
    need((draw is None or type(draw) is int) and (c, draw) in versions(split), "Unavailable condition")
    root = Path(root)
    key = version_key(c, draw)
    pin = read(root / "pins" / f"{split}.json")
    raw = (root / split / f"{role}.json").read_bytes()
    need(pin["state"] == "accepted" and pin["split"] == split and
         pin[role] == sha256(raw).hexdigest(), f"Unaccepted {split} {role}")
    manifest = json.loads(raw)
    need(manifest["role"] == role and manifest["split"] == split and
         manifest["registration"] == pin["registration"], "Mismatched public/truth identity")
    seen = set()
    fields = PUBLIC if role == "public" else TRUTH
    for i, digest in enumerate(manifest["versions"][key]):
        data = load_arrays(root / split / role / key / f"{i:04d}.npz", digest, fields)
        n = min(BATCH, SIZES[split] - i * BATCH)
        need(n > 0 and all(len(a) == n for a in data.values()), f"Invalid batch {key}/{i}")
        for j in range(n):
            row = {k: v[j].item() if v[j].ndim == 0 else v[j] for k, v in data.items()}
            token = row["token"]
            need(type(token) is str and len(token) == 64 and token not in seen, "Invalid token")
            seen.add(token)
            yield row
    need(len(seen) == SIZES[split], "Incomplete split")


def iter_public(root, split, condition, draw):
    """按 video/anchor 升序返回匿名输入。球 41 帧，20 帧特征取 ball[10:30]。"""
    return _iterate(root, split, condition, draw, "public")


def iter_truth(root, split, condition, draw):
    """仅供评分，使用方核对已封存预测的 token 后连接。无偏移时 direction 全零。"""
    return _iterate(root, split, condition, draw, "truth")
