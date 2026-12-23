"""Volleyball 含球 MP-GCN 正式训练交接。加载输入时不打开标签文件。"""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

SCHEMA = "atsr.volleyball.mpgcn.clean-ref.v1"
SHAPE = (4, 4, 20, 216, 1)
CLASSES = ("r_set", "l_set", "r_spike", "l_spike", "r_pass", "l_pass", "r_winpoint", "l_winpoint")
PARENT = (0, 0, 0, 1, 2, 0, 0, 5, 6, 7, 8, 0, 0, 11, 12, 13, 14, 10)
CONTRACT = "9ad8ca383c625e1dd22ba7f0545a80382bcf56c438a8c9c2b5051b9100dca5e1"
# P0 分区登记。另固定独立复算得到的全量四路分量及监督准备交接件摘要。
PINS = {
    "train": dict(
        size=2720, videos=31,
        identity="ed79934dd54cd43de7b0b955fa7e3ca9bb05706bfbc7282a5be4bdd81546338a",
        sources="66dd8d85d9d17f792d3b92e3142a49485ad83d2e8857fd3f331d35f1abe9e740",
        clean_ref="21d3d3c8d126ee466c9b40ea88159549bf8f4088e24ae2ff86aab1b72df78a4b",
        labels="ee269e2804c27e0cdbcb19033b10955da5662cde1e365f429bbb48d1ea957107",
    ),
    "validation": dict(
        size=773, videos=8,
        identity="b049ae954c30390bc0d03577b7d886da1728373ab7833a2d5d3dace805324355",
        sources="90eec9adef2920e389d42c66cd623f1c5a362038dce1720226d377f3f14d94a9",
        clean_ref="928952ed88f472481a5999d30981f9b6273ad562aefed8f4979693d976c58993",
        labels="4674bdb9036ca5390184f9ba6905c0089cbf0759929cb9db7a2a1f88226f1e21",
    ),
}


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _fingerprint(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(raw).hexdigest()


def _checked(path, expected):
    _need(path.resolve() == path.absolute(), f"Unexpected file location: {path.name}")
    payload = path.read_bytes()
    _need(sha256(payload).hexdigest() == expected, f"Digest mismatch: {path.name}")
    return payload


def _manifest(path, pin):
    d = json.loads(_checked(path / "manifest.json", pin))
    _need(
        set(d) == {"schema", "contract", "partitions"}
        and d["schema"] == SCHEMA and _fingerprint(d["contract"]) == CONTRACT
        and d["contract"]["classes"] == list(CLASSES)
        and d["contract"]["shape"] == list(SHAPE)
        and set(d["partitions"]) == set(PINS),
        "Unexpected data contract",
    )
    seen = set()
    for split, expected in PINS.items():
        part = d["partitions"][split]
        _need(
            set(part) == {"keys", "sources", "inputs_sha256", "clean_ref", "labels_sha256"}
            and part["sources"] == expected["sources"]
            and part["labels_sha256"] == expected["labels"]
            and len(part["keys"]) == len(part["clean_ref"]) == expected["size"]
            and _fingerprint([[split, *k] for k in part["keys"]]) == expected["identity"]
            and _fingerprint(part["clean_ref"]) == expected["clean_ref"],
            f"{split}: wrong keys, sources or Clean-Ref",
        )
        videos = {v for v, _ in part["keys"]}
        _need(len(videos) == expected["videos"] and not seen.intersection(videos), "Video split mismatch")
        seen.update(videos)
    return d["partitions"]


def _reconstruct(xy, ball, angles):
    # 按作者的 float64 中间量重建，B 的角度保留制作端算出的 float32 字节。
    n = len(xy)
    j = np.empty((n, 2, 20, 12, 18), dtype=np.float64)
    j[..., :17] = xy.transpose(0, 4, 1, 2, 3)
    j[..., 17] = ball[:, 10:30].transpose(0, 2, 1)[..., None]
    bone = j - j[..., PARENT]
    out = np.zeros((n, *SHAPE), dtype=np.float32)
    f = out.reshape(n, 4, 4, 20, 12, 18)
    f[:, 0, :2] = j
    f[:, 0, 2:] = j - j[..., :1]
    f[:, 2, :2] = bone
    f[:, 2, 2:] = angles.reshape(n, 2, 20, 12, 18)
    for stream, values in ((1, j), (3, bone)):
        f[:, stream, :2, :18] = values[:, :, 1:19] - values[:, :, :18]
        f[:, stream, 2:, :18] = values[:, :, 2:] - values[:, :, :18]
    return out


def _inputs(path, split, part):
    n = len(part["keys"])
    raw = _checked(path / f"{split}.inputs.npz", part["inputs_sha256"])
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        _need(z.files == ["xy", "ball", "angles"], f"{split}: unexpected input fields")
        xy, ball, angles = z["xy"], z["ball"], z["angles"]
    del raw
    for a, shape, dtype in (
        (xy, (n, 20, 12, 17, 2), "<f4"),
        (ball, (n, 41, 2), "<i8"),
        (angles, (n, 2, 20, 216), "<f4"),
    ):
        _need(a.shape == shape and a.dtype.str == dtype and np.isfinite(a).all(), f"{split}: invalid input")
    keys = [f"{split}/{v}-{anchor}" for v, anchor in part["keys"]]
    features = np.empty((n, *SHAPE), dtype=np.float32)
    for start in range(0, n, 32):
        sl = slice(start, start + 32)
        features[sl] = _reconstruct(xy[sl], ball[sl], angles[sl])
    for key, x, expected in zip(keys, features, part["clean_ref"], strict=True):
        _need(sha256(x).hexdigest() == expected, f"{key}: Clean-Ref mismatch")
    return keys, torch.from_numpy(features)


def load_inputs(path: Path, manifest_sha256: str):
    """顺序为视频号、锚帧整数升序。采样器在此后独立打乱训练索引。"""
    path = Path(path)
    parts = _manifest(path, manifest_sha256)
    return (*_inputs(path, "train", parts["train"]), *_inputs(path, "validation", parts["validation"]))


def load_labels(path: Path, manifest_sha256: str, split: str):
    """仅监督或独立评分端调用。验证端由调用者在完整预测验封后接入。"""
    _need(split in PINS, "Expected train or validation")
    path = Path(path)
    part = _manifest(path, manifest_sha256)[split]
    rows = json.loads(_checked(path / f"{split}.labels.json", part["labels_sha256"]))
    _need(len(rows) == len(part["keys"]), f"{split}: incomplete supervision")
    targets = []
    for row, key in zip(rows, part["keys"], strict=True):
        _need(len(row) == 3 and row[:2] == key, f"{split}: supervision order mismatch")
        targets.append(CLASSES.index(row[2].replace("-", "_")))
    return torch.tensor(targets, dtype=torch.long, device="cpu")
