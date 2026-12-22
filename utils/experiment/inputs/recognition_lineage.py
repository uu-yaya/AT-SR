"""补充合成 P5 的视频划分。仅模拟名册绑定，不生成训练经历。"""

from utils.io import need, save, sha
from utils.readers.volleyball_inventory import EXPECTED
from .. import mpgcn_series
from ..mpgcn_validation import ticket
from ..inputs.build import fingerprint
from ..mpgcn_verify import version


def synthetic_roster(split):
    """按固定顺序将合成键分配到互斥的视频编号。"""
    videos, n = EXPECTED[split]
    train_videos = EXPECTED["train"][0]
    # 与 V01 的合成测试视频编号分开。
    offset = 200 if split == "train" else 200 + train_videos
    names = (
        [f"synthetic/train/{i:04d}" for i in range(n)]
        if split == "train"
        else ticket()["members"]
    )
    quotient, remainder = divmod(n, videos)
    keys = [
        (offset + v, 100 + 20 * i)
        for v in range(videos)
        for i in range(quotient + int(v < remainder))
    ]
    return [
        dict(video=v, anchor=f, member=k) for k, (v, f) in zip(names, keys, strict=True)
    ]


def lineage(series, series_sha256):
    header, rounds = mpgcn_series.manifest(series, series_sha256)
    need(
        header["schema"] == "atsr.verify.synthetic.series.v2" and len(rounds) == 65,
        "Expected all synthetic P5 epochs with graph and features",
    )
    train = synthetic_roster("train")
    validation = synthetic_roster("validation")
    roster_id = fingerprint(validation)
    return dict(
        schema="atsr.recognition.synthetic.lineage.v1",
        mode="Verify",
        origin="synthetic-from-scratch-scenario",
        training_executed=False,
        run=header["run"],
        selection="validation",
        train=train,
        validation=validation,
        series_sha256=series_sha256,
        header_sha256=fingerprint(header),
        rounds=[dict(**r, validation_id=roster_id) for r in rounds],
        version=version(
            "utils/experiment/inputs/recognition_lineage.py",
            "utils/readers/volleyball_inventory.py",
        ),
    )


def register(source, *, series_sha256, out):
    record = lineage(source, series_sha256)
    path = out / "lineage.json"
    save(path, record)
    return dict(
        lineage=str(path),
        lineage_sha256=sha(path),
        run=record["run"],
        training_executed=False,
        formal_eligible=False,
    )
